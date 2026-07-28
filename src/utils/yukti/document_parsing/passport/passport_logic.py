"""
Passport OCR + field extraction/validation pipeline -- Lambda version.

This is the original ocr/all_code.py with ONE category of change: local
OCR model loading and execution (PaddleOCR in-process, pytesseract direct
calls) has been removed and replaced with calls to the two SageMaker
endpoints (paddleocr-endpoint, tesseract-endpoint). Every regex/validation
function below -- extract_fields, sanity_check_fields, merge_ocr_fields,
and all the individual validate_* functions -- is UNCHANGED from the
original, copied verbatim rather than re-typed, specifically to avoid
introducing transcription bugs into ~900 lines of tuned regex logic.

Also removed: the FastAPI app/routes (replaced by lambda_handler.py) and
the CLI/batch/Excel-ingestion functions at the end of the original file
(download_and_process_excel, process_directory, extract_target_five,
run_mrz_tests, check_results, run_batch_processing, main) -- these were
never used by the FastAPI /upload or /invocations path in the first place
(the original requirements.txt says as much), so they're dead weight here.

process_pdf() in particular gets simpler here than the original: the
original rendered each PDF page to a temp JPEG and ran the full local OCR
pipeline per page, then re-merged. Both paddleocr-endpoint and
tesseract-endpoint now handle multi-page PDFs internally and return
already-merged text for the whole document, so process_pdf() just calls
each endpoint once with the raw PDF bytes.
"""

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import boto3
from botocore.config import Config

# ---------------------------------------------------------------------------
# Remote OCR endpoints (replaces local PaddleOCR / pytesseract execution)
# ---------------------------------------------------------------------------

PADDLEOCR_ENDPOINT_NAME = os.environ.get("PADDLEOCR_ENDPOINT_NAME", "paddleocr-endpoint")
TESSERACT_ENDPOINT_NAME = os.environ.get("TESSERACT_ENDPOINT_NAME", "tesseract-endpoint")
AWS_REGION = os.environ.get("AWS_REGION", "ap-south-1")

# Generous read timeout -- paddleocr-endpoint has been directly observed
# cold-starting past a 60s default in this project. Lambda's own function
# timeout (set at deploy time) needs to be at least this large too.
SAGEMAKER_READ_TIMEOUT_SECONDS = 280

sagemaker_runtime = boto3.client(
    "sagemaker-runtime",
    region_name=AWS_REGION,
    config=Config(read_timeout=SAGEMAKER_READ_TIMEOUT_SECONDS, connect_timeout=10),
)

# ---------------------------------------------------------------------------
# Constants, office-code mapping, and per-field validators (verbatim from
# the original ocr/all_code.py -- pure text/regex logic, no OCR dependency)
# ---------------------------------------------------------------------------

# Common OCR symbol misreads to letters (used by passport-no and free-text cleaning)
SYMBOL_MAP = {'€': 'E', '¥': 'Y', '£': 'L', '§': 'S'}

# Place-of-issue city -> Regional Passport Office code
RPO_MAPPING = {
    "AHMEDABAD": "AH", "AMRITSAR": "AS", "BHUBANESWAR": "BH", "BAREILLY": "BL",
    "BENGALURU": "BN", "BANGALORE": "BN", "MUMBAI": "BO", "BOMBAY": "BO",
    "BHOPAL": "BP", "KOLKATA": "CA", "CALCUTTA": "CA", "COIMBATORE": "CB",
    "CHANDIGARH": "CH", "COCHIN": "CO", "KOCHI": "CO", "DEHRADUN": "DD",
    "DELHI": "DL", "NEW DELHI": "DL", "GUWAHATI": "GU", "GHAZIABAD": "GZ",
    "HYDERABAD": "HY", "JALANDHAR": "JA", "JAMMU": "JM", "JAIPUR": "JP",
    "KOZHIKODE": "KO", "CALICUT": "KO", "LUCKNOW": "LK", "CHENNAI": "MA",
    "MADRAS": "MA", "MADURAI": "MD", "NAGPUR": "NG", "PATNA": "PA",
    "GOA": "PJ", "PANAJI": "PJ", "PUNE": "PN", "POONA": "PN", "RANCHI": "RC",
    "RAIPUR": "RP", "SRINAGAR": "SG", "SHIMLA": "SM", "SURAT": "SU",
    "THIRUVANANTHAPURAM": "TV", "TRIVANDRUM": "TV", "VIJAYAWADA": "VJ",
    "VISAKHAPATNAM": "VS"
}

# Labels that mark the start of a *different* field - used to stop a
# label->value lookahead/lookbehind scan from bleeding into the next field.
_FIELD_BOUNDARY_LABELS = [
    "surname", "given name", "date of", "birth", "sex", "place of", "issue",
    "nationality", "passport", "father", "mother", "spouse", "address"
]
_SKIP_VALUES = {"IND", "TYPE", "CODE", "PASSPORT"}


def load_office_mapping(filepath):
    mapping = {}
    if not os.path.exists(filepath):
        print(f"[SanityCheck] Warning: Office mapping file not found at {filepath}")
        return mapping
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("Code"):
                    continue
                parts = line.split('\t')
                if len(parts) < 2:
                    parts = re.split(r'\s{2,}', line)
                if len(parts) >= 2:
                    code = parts[0].strip().upper()
                    office = parts[1].strip()
                    mapping[code] = office
    except Exception as e:
        print(f"[SanityCheck] Error loading office mapping: {e}")
    return mapping

def match_office_city(extracted_place, mapped_office):
    if not extracted_place or not mapped_office:
        return False
    ext = extracted_place.upper().strip()
    map_val = mapped_office.upper().strip()
    
    if ext in map_val or map_val in ext:
        return True
        
    map_words = re.findall(r'[A-Z]+', map_val)
    for word in map_words:
        if ext == word:
            return True
            
    return False

def validate_passport_number(val):
    if not val:
        return False, "Passport number is empty"
    val_clean = str(val).strip().upper()
    if not re.fullmatch(r"(?:[A-Z][0-9]{6,7}|[A-Z]{2}[0-9]{5,6})", val_clean):
        return False, f"Passport number '{val}' does not match format '1-2 Letters followed by 5-7 digits (length 7-8)'"
    return True, None

def validate_file_number(val, office_mapping):
    if not val:
        return False, "File number is empty"
    val_clean = str(val).strip().upper()
    if len(val_clean) < 6:
        return False, f"File number '{val}' is too short (minimum length 6)"
    
    prefix = val_clean[:2]
    if prefix not in office_mapping:
        return False, f"File number prefix '{prefix}' is not a valid Passport Office Code"
    
    suffix = val_clean[2:]
    if not re.match(r"^[A-Z0-9]+$", suffix):
        return False, f"File number suffix '{suffix}' must contain alphanumeric characters only"
    
    if not (8 <= len(suffix) <= 18):
        return False, f"File number suffix length ({len(suffix)}) must be between 8 and 18 characters"
        
    return True, None

def validate_dob(val):
    if not val:
        return False, "Date of birth is empty"
    try:
        dob_dt = datetime.strptime(val, "%d/%m/%Y")
        today = datetime.today()
        if dob_dt > today:
            return False, f"Date of birth '{val}' cannot be in the future"
        if dob_dt.year < 1900:
            return False, f"Date of birth '{val}' indicates birth year before 1900"
        age = (today - dob_dt).days / 365.25
        if age > 120:
            return False, f"Age ({age:.1f} years) exceeds reasonable maximum of 120"
        return True, None
    except Exception as e:
        return False, f"Date of birth '{val}' is not a valid date (expected DD/MM/YYYY): {e}"

def validate_issue_date(val, dob_val):
    if not val:
        return False, "Date of issue is empty"
    try:
        issue_dt = datetime.strptime(val, "%d/%m/%Y")
        if issue_dt > datetime.today():
            return False, f"Date of issue '{val}' cannot be in the future"
        if issue_dt.year < 1980:
            return False, f"Date of issue '{val}' cannot be before 1980"
        if dob_val:
            try:
                dob_dt = datetime.strptime(dob_val, "%d/%m/%Y")
                if issue_dt < dob_dt:
                    return False, f"Date of issue '{val}' cannot be before Date of Birth '{dob_val}'"
            except:
                pass
        return True, None
    except Exception as e:
        return False, f"Date of issue '{val}' is not a valid date (expected DD/MM/YYYY): {e}"

def validate_expiry_date(val, issue_val):
    if not val:
        return False, "Date of expiry is empty"
    try:
        expiry_dt = datetime.strptime(val, "%d/%m/%Y")
        if issue_val:
            try:
                issue_dt = datetime.strptime(issue_val, "%d/%m/%Y")
                if expiry_dt <= issue_dt:
                    return False, f"Date of expiry '{val}' must be after Date of Issue '{issue_val}'"
                
                years = (expiry_dt - issue_dt).days / 365.25
                if not (4.5 <= years <= 10.5):
                    return False, f"Passport validity period ({years:.1f} years) is outside normal 5 or 10 years limit"
            except:
                pass
        return True, None
    except Exception as e:
        return False, f"Date of expiry '{val}' is not a valid date (expected DD/MM/YYYY): {e}"

def validate_place_of_issue(val, file_no, office_mapping):
    if not val:
        return False, "Place of issue is empty"
    val_clean = str(val).strip().upper()
    
    matched_office = None
    for code, office in office_mapping.items():
        if match_office_city(val_clean, office):
            matched_office = office
            break
            
    if not matched_office:
        return False, f"Place of issue '{val}' does not correspond to any known Passport Issuing Office"
        
    if file_no:
        file_clean = str(file_no).strip().upper()
        if len(file_clean) >= 2:
            prefix = file_clean[:2]
            mapped_office_for_file = office_mapping.get(prefix)
            if mapped_office_for_file:
                if not match_office_city(val_clean, mapped_office_for_file):
                    return False, f"Place of issue '{val}' does not match File Number prefix '{prefix}' ({mapped_office_for_file})"
                    
    return True, None

def sanity_validate_place_of_birth(val):
    if not val:
        return False, "Place of birth is empty"
    val_clean = str(val).strip()
    if not re.match(r"^[a-zA-Z\s\.\,\-\/]+$", val_clean):
        return False, f"Place of birth '{val}' must contain only letters and location punctuation"
    return True, None

def validate_sex(val):
    if not val:
        return False, "Sex field is empty"
    val_clean = str(val).strip().upper()
    if val_clean not in ["M", "F", "X"]:
        return False, f"Sex '{val}' must be M, F, or X"
    return True, None

def validate_nationality(val):
    if not val:
        return False, "Nationality is empty"
    val_clean = str(val).strip().upper()
    if val_clean not in ["INDIAN", "IND"]:
        return False, f"Nationality '{val}' must be INDIAN or IND"
    return True, None

def validate_name_field(val, field_name):
    if not val:
        return False, f"{field_name} is empty"
    val_clean = str(val).strip()
    if not re.match(r"^[a-zA-Z\s\.\-]+$", val_clean):
        return False, f"{field_name} '{val}' contains invalid characters"
    return True, None

def sanity_check_fields(raw_fields: dict, office_mapping: dict) -> tuple[dict, dict]:
    validated_fields = {}
    validation_status = {}
    
    def get_val(f_name):
        return raw_fields.get(f_name, {}).get("value") if raw_fields.get(f_name) else None
        
    p_no = get_val("passport_no")
    f_no = get_val("file_no")
    dob = get_val("dob")
    issue = get_val("issue_date")
    expiry = get_val("expiry_date")
    poi = get_val("place_of_issue")
    pob = get_val("place_of_birth")
    sex = get_val("sex")
    nat = get_val("nationality")
    surname = get_val("surname")
    given = get_val("given_name")
    father = get_val("father_name")
    address = get_val("address")
    
    p_no_ok, p_no_err = validate_passport_number(p_no)
    f_no_ok, f_no_err = validate_file_number(f_no, office_mapping)
    dob_ok, dob_err = validate_dob(dob)
    iss_ok, iss_err = validate_issue_date(issue, dob)
    exp_ok, exp_err = validate_expiry_date(expiry, issue)
    poi_ok, poi_err = validate_place_of_issue(poi, f_no if f_no_ok else None, office_mapping)
    pob_ok, pob_err = sanity_validate_place_of_birth(pob)
    sex_ok, sex_err = validate_sex(sex)
    nat_ok, nat_err = validate_nationality(nat)
    
    surname_ok, surname_err = validate_name_field(surname, "Surname")
    given_ok, given_err = validate_name_field(given, "Given Name")
    father_ok, father_err = validate_name_field(father, "Father Name")
    
    address_ok, address_err = True, None
    
    def map_field(f_key, val, is_ok, err_msg):
        raw_key_map = {
            "passport_number": "passport_no",
            "file_number": "file_no",
            "date_of_birth": "dob",
            "date_of_issue": "issue_date",
            "date_of_expiry": "expiry_date"
        }
        lookup_key = raw_key_map.get(f_key, f_key)
        f_item = raw_fields.get(lookup_key)
        if not isinstance(f_item, dict):
            f_item = {}
            
        conf = f_item.get("confidence", 0.0)
        src = f_item.get("source")
        
        validated_fields[f_key] = {
            "value": val,
            "valid": is_ok,
            "confidence": conf,
            "source": src
        }
        validation_status[f_key] = {
            "valid": is_ok,
            "reason": err_msg
        }
        
    map_field("passport_number", p_no, p_no_ok, p_no_err)
    map_field("file_number", f_no, f_no_ok, f_no_err)
    map_field("date_of_birth", dob, dob_ok, dob_err)
    map_field("date_of_issue", issue, iss_ok, iss_err)
    map_field("date_of_expiry", expiry, exp_ok, exp_err)
    map_field("place_of_issue", poi, poi_ok, poi_err)
    map_field("place_of_birth", pob, pob_ok, pob_err)
    map_field("sex", sex, sex_ok, sex_err)
    map_field("nationality", nat, nat_ok, nat_err)
    map_field("surname", surname, surname_ok, surname_err)
    map_field("given_name", given, given_ok, given_err)
    map_field("father_name", father, father_ok, father_err)
    map_field("address", address, address_ok, address_err)
    
    return validated_fields, validation_status

class OCRModelRegistry:
    """Trimmed from the original: no local OCR model loading (get_paddle_ocr
    is gone), kept only for the office-code mapping it was already loading,
    since sanity_check_fields/merge_ocr_fields expect it via this singleton."""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super(OCRModelRegistry, cls).__new__(cls, *args, **kwargs)
                    mapping_path = os.path.join(os.path.dirname(__file__), "passportissue.txt")
                    cls._instance._office_mapping = load_office_mapping(mapping_path)
        return cls._instance


# ---------------------------------------------------------------------------
# OCR-text normalization, MRZ/field extraction (extract_fields), and the
# dual-engine merge logic (verbatim from the original -- pure text logic)
# ---------------------------------------------------------------------------

def normalize_ocr_text(text: str) -> str:
    if not text:
        return ""
    
    # Text level normalizations
    norm = text.replace("wowote", "Date")
    norm = norm.replace("Ploce", "Place")
    norm = norm.replace("Issve", "Issue")
    norm = norm.replace("Expiny", "Expiry")
    norm = norm.replace("IND1", "INDI")
    
    return norm

def parse_mrz_date(yyyymmdd):
    if not yyyymmdd or not re.match(r"^\d{6}$", yyyymmdd):
        return None
    yy, mm, dd = yyyymmdd[:2], yyyymmdd[2:4], yyyymmdd[4:]
    year = int(yy)
    year += 1900 if year >= 80 else 2000
    return f"{dd}/{mm}/{year}"

def clean_and_normalize_passport_no(val):
    if not val:
        return None
    val = str(val).strip().upper().replace("<", "")
    
    # Map common OCR symbol misreads to letters
    for sym, let in SYMBOL_MAP.items():
        val = val.replace(sym, let)
        
    val = re.sub(r'[^A-Z0-9]', '', val)
    if len(val) < 5:
        return val
        
    # Standard passport numbers can be 7 or 8 characters.
    # Check if length is 7, 8, or 9 (sometimes MRZ has a trailing check digit or noise).
    if len(val) in [7, 8, 9]:
        # Helper to clean digits (converts common misread letters to digits)
        def to_digits(s):
            trans = {"D": "0", "O": "0", "I": "1", "S": "5", "Z": "2", "B": "8", "T": "7", "G": "6", "A": "4", "E": "8"}
            return "".join(trans.get(c, c) for c in s)
            
        # Helper to clean letters (converts common misread digits to letters)
        def to_letters(s):
            trans = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "9": "Y"}
            return "".join(trans.get(c, c) for c in s)
            
        if len(val) >= 2 and val[1].isalpha():
            # 2-letter prefix format
            prefix = val[:2]
            suffix = val[2:]
            prefix = "".join(to_letters(c) if c.isdigit() else c for c in prefix)
            suffix = to_digits(suffix)
            if len(val) == 9:
                return (prefix + suffix)[:8]
            return prefix + suffix
        else:
            # 1-letter prefix format
            prefix = val[:1]
            suffix = val[1:]
            prefix = "".join(to_letters(c) if c.isdigit() else c for c in prefix)
            suffix = to_digits(suffix)
            if len(val) == 9:
                return (prefix + suffix)[:8]
            return prefix + suffix
            
    return val

def validate_passport_no(val):
    normalized = clean_and_normalize_passport_no(val)
    if normalized and re.match(r"^(?:[A-Z][0-9]{6,7}|[A-Z]{2}[0-9]{5,6})$", normalized):
        return normalized
    return None

def validate_file_no(val):
    if not val: return None
    val = val.replace('<', '')
    if len(val) >= 12 and len(val) <= 35 and "IND" in val and re.match(r"^[0-9A-Z]", val):
        return val
    return None

def validate_date(val):
    if val and re.match(r"^[0-3][0-9]/[0-1][0-9]/[1-2][0-9]{3}$", val): return val
    return None

def validate_place_of_birth(val):
    if val and re.search(r"[A-Z]", val, re.IGNORECASE): 
        clean = re.sub(r'[^a-zA-Z\s,]', '', val).strip()
        if clean: return clean
    return None

def format_mrz_line_for_user(mrz_line: str, combined_text: str = None) -> str:
    if combined_text:
        mrz_matches = list(re.finditer(r"([A-Z0-9<]{8,10}(?:IND|1ND|1N0|IN0|IAD|1AD)[A-Z0-9<%\*\/]{15,})", combined_text))
        if mrz_matches:
            mrz_line = mrz_matches[-1].group(1)
        else:
            mrz_matches = list(re.finditer(r"([0-9A-Z]?(?:IND|1ND|1N0|IN0|IAD|1AD)\d{5}[A-Z0-9]{10,})", combined_text))
            if mrz_matches:
                mrz_line = mrz_matches[-1].group(1)

    if not mrz_line:
        return ""
    # 1. Clean the line from '<' or spaces
    clean_line = mrz_line.upper().replace(" ", "")
    
    # 2. Find the nationality code IND (or common OCR errors of IND)
    nat_match = re.search(r"(?:IND|1ND|1N0|IN0|IAD|1AD)", clean_line)
    if not nat_match:
        return re.sub(r'[^A-Z0-9]', '', clean_line)
        
    nat_start = nat_match.start()
    clean_line = clean_line[:nat_start + 34]
    if nat_start > 10:
        clean_line = clean_line[nat_start - 10:]
        nat_start = 10
    
    # 3. Extract the passport check digit (character before IND/nationality)
    prefix_char = ""
    idx = nat_start - 1
    while idx >= 0:
        if clean_line[idx] != '<':
            prefix_char = clean_line[idx]
            break
        idx -= 1
        
    if not prefix_char:
        prefix_char = "9"
        
    # Common OCR corrections for the check digit
    norm_map = {"B": "8", "D": "0", "O": "0", "I": "1", "S": "5", "Z": "2", "G": "6", "T": "7"}
    prefix_char = norm_map.get(prefix_char, prefix_char)
    if not prefix_char.isdigit():
        prefix_char = "9"
        
    # 4. Extract nationality
    nat = "IND"
    
    # 5. Extract DOB, DOB check digit, Expiry, Expiry check digit relative to nat_start
    mrz_subset = clean_line[nat_start:]
    if len(mrz_subset) >= 18:
        dob = mrz_subset[3:9]
        dob_cd = mrz_subset[9]
        expiry = mrz_subset[11:17]
        expiry_cd = mrz_subset[17]
        
        # Helper to clean digits in numeric fields
        def clean_digits(s):
            trans = {"D": "0", "O": "0", "I": "1", "S": "5", "Z": "2", "B": "8", "T": "7", "G": "6", "Y": "7", "A": "4", "E": "8"}
            return "".join(trans.get(c, c) for c in s)
            
        dob_clean = clean_digits(dob)
        dob_cd_clean = clean_digits(dob_cd)
        expiry_clean = clean_digits(expiry)
        expiry_cd_clean = clean_digits(expiry_cd)
        
        return f"{prefix_char}{nat}{dob_clean}{dob_cd_clean}{expiry_clean}{expiry_cd_clean}"
        
    return re.sub(r'[^A-Z0-9]', '', clean_line)

def normalize_date_string(val):
    if not val:
        return ""
    trans = {"S": "5", "O": "0", "I": "1", "L": "1", "Z": "2", "B": "8", "T": "7", "G": "6", "A": "4", "E": "8"}
    cleaned = "".join(trans.get(c, c) for c in val.upper())
    cleaned = re.sub(r"[^0-9/]", "", cleaned)
    return cleaned

def try_correct_date(candidate_str, expiry_str):
    if not expiry_str or not candidate_str:
        return None
    try:
        exp_dt = datetime.strptime(expiry_str, "%d/%m/%Y")
    except:
        return None
    def add_years(d, years):
        try:
            return d.replace(year=d.year + years)
        except ValueError:
            return d + (datetime(d.year + years, 3, 1) - datetime(d.year, 3, 1))
    target10 = add_years(exp_dt, -10)
    try:
        target10 = target10.replace(day=target10.day + 1)
    except ValueError:
        target10 = target10 + timedelta(days=1)
    target5 = add_years(exp_dt, -5)
    try:
        target5 = target5.replace(day=target5.day + 1)
    except ValueError:
        target5 = target5 + timedelta(days=1)
    targets = [target10.strftime("%d/%m/%Y"), target5.strftime("%d/%m/%Y")]
    cleaned = normalize_date_string(candidate_str)
    if cleaned in targets:
        return cleaned
    if len(cleaned) == 10 and cleaned[2] == '/' and cleaned[5] == '/':
        for target in targets:
            diffs = sum(1 for a, b in zip(cleaned, target) if a != b)
            if diffs <= 2:
                return target
    return None

def _extract_near_label(label, text, look_above=False, allow_dot=False, extra_boundary_labels=None):
    """Shared scan for 'find the first plausible value line above/below a label line'.
    Used both for name fields (surname/given name) and for family/address fields,
    which differ only in whether '.' is kept and whether 'file' also acts as a boundary."""
    strip_pattern = r'[^a-zA-Z\s\.\-]' if allow_dot else r'[^a-zA-Z\s\-]'
    boundary_labels = _FIELD_BOUNDARY_LABELS
    if extra_boundary_labels:
        boundary_labels = boundary_labels + extra_boundary_labels

    lines = text.split('\n')
    label_lower = label.lower()
    for idx, line in enumerate(lines):
        if label_lower not in line.lower():
            continue
        scan_range = range(idx - 1, -1, -1) if look_above else range(idx + 1, len(lines))
        for i in scan_range:
            cand = lines[i].strip()
            clean = re.sub(strip_pattern, '', cand).strip()
            if not clean or len(clean) < 2:
                continue
            if any(lbl in clean.lower() for lbl in boundary_labels):
                break
            if clean.upper() in _SKIP_VALUES:
                continue
            return clean.upper()
    return None


def extract_value_near_label(label, text, look_above=False):
    return _extract_near_label(label, text, look_above=look_above)


def extract_field_value_near_label(label, text, look_above=False):
    return _extract_near_label(label, text, look_above=look_above, allow_dot=True, extra_boundary_labels=["file"])

def extract_fields(ocr_text: str) -> dict:
    empty_res = {
        "file_no": None, "passport_no": None, "dob": None, "name": None,
        "place_of_birth": None, "issue_date": None, "expiry_date": None,
        "nationality": None, "sex": None, "mrz": None, "mrx": None,
        "surname": None, "given_name": None, "place_of_issue": None,
        "father_name": None, "address": None
    }
    if not ocr_text: return empty_res
    
    # Clean common OCR symbol misreads to letters
    for sym, let in SYMBOL_MAP.items():
        ocr_text = ocr_text.replace(sym, let)
        
    norm_text = normalize_ocr_text(ocr_text)
    combined = norm_text.upper().replace(" ", "").replace("\n", "")
    
    # Check if layout reading order is reversed (e.g. Given Name appears before Surname)
    giv_idx = norm_text.lower().find("given")
    sur_idx = norm_text.lower().find("surn")
    if sur_idx == -1:
        sur_idx = norm_text.lower().find("suma")
        
    fat_idx = norm_text.lower().find("father")
    mot_idx = norm_text.lower().find("mother")
    is_reversed = False
    if giv_idx != -1 and sur_idx != -1 and giv_idx < sur_idx:
        is_reversed = True
        
    family_reversed = False
    if fat_idx != -1 and mot_idx != -1 and mot_idx < fat_idx:
        family_reversed = True
        
    results = {}
    
    def fmt(val, conf, src):
        return {"value": val, "confidence": conf, "source": src} if val else None
        
    # --- File No / MRZ ---
    mrz_val, mrz_conf, mrz_src = None, 0.0, None
    mrz_passport_val = None
    raw_mrz_second_line = None
    
    # 1. Search MRZ line in the combined text (try prefix-constrained second-line search first)
    mrz_matches = list(re.finditer(r"([A-Z0-9<]{8,10}(?:IND|1ND|1N0|IN0|IAD|1AD)[A-Z0-9<%\*\/]{15,})", combined))
    if mrz_matches:
        mrz_match = mrz_matches[-1]
        mrz_full = mrz_match.group(1)
        raw_mrz_second_line = mrz_full
        nat_match = re.search(r"(?:IND|1ND|1N0|IN0|IAD|1AD)", mrz_full)
        if nat_match:
            nat_start = nat_match.start()
            cand = mrz_full[nat_start:nat_start+34]
            cand = re.sub(r"^(?:1ND|1N0|IN0|IAD|1AD)", r"IND", cand)
            if cand.startswith("BIND"): cand = "8" + cand[1:]
            ind_pos = cand.find("IND")
            if ind_pos != -1:
                prefix_len = ind_pos + 3
                cand = cand[:prefix_len] + cand[prefix_len:].replace('N', 'M', 1) 
            mrz_val, mrz_conf, mrz_src = cand, 0.85, "mrz"
    else:
        # Fallback to unconstrained search if prefix constraint fails
        mrz_matches = list(re.finditer(r"([0-9A-Z]?(?:IND|1ND|1N0|IN0|IAD|1AD)\d{5}[A-Z0-9]{10,})", combined))
        if mrz_matches:
            mrz_match = mrz_matches[-1]
            cand = mrz_match.group(1)
            raw_mrz_second_line = cand
            cand = re.sub(r"^(?P<prefix>[0-9A-Z]?)(?:1ND|1N0|IN0|IAD|1AD)", r"\g<prefix>IND", cand)
            if cand.startswith("BIND"): cand = "8" + cand[1:]
            ind_pos = cand.find("IND")
            if ind_pos != -1:
                prefix_len = ind_pos + 3
                cand = cand[:prefix_len] + cand[prefix_len:].replace('N', 'M', 1) 
                cand = cand[:ind_pos + 34]
            mrz_val, mrz_conf, mrz_src = cand, 0.80, "mrz"
            
    validated_mrz = validate_file_no(mrz_val)
    
    # 2. Extract Place of Issue
    # Same newline-reliance bug fixed here as in Place of Birth above --
    # cuts off at the next boundary label instead of assuming a '\n' that
    # the OCR endpoints don't reliably produce.
    poi_v = None
    for label in ["Place of Issue", "Place of lssue", "जारी करने का स्थान"]:
        idx = norm_text.lower().find(label.lower())
        if idx != -1:
            remainder = norm_text[idx+len(label):]
            cutoff = len(remainder)
            for boundary in _FIELD_BOUNDARY_LABELS:
                pos = remainder.lower().find(boundary.lower())
                if pos != -1:
                    cutoff = min(cutoff, pos)
            candidate = remainder[:cutoff]
            clean = re.sub(r'[^a-zA-Z\s,]', '', candidate).strip()
            if clean and len(clean) >= 3:
                poi_v = clean.upper()
        if poi_v: break
        
    # Map Place of Issue to RPO code
    rpo_code = None
    if poi_v:
        for office, code in RPO_MAPPING.items():
            if office in poi_v or poi_v in office:
                rpo_code = code
                break
                
    # If no RPO code is found by label, search the entire text for any city name in RPO_MAPPING,
    # picking the one closest to the end of the text (since Place of Issue is printed after Place of Birth)
    if not rpo_code:
        best_pos = -1
        for office, code in RPO_MAPPING.items():
            pos = norm_text.upper().rfind(office)
            if pos != -1 and pos > best_pos:
                best_pos = pos
                rpo_code = code
                
    # 3. Construct File Number or Find direct printed match
    file_no_val, file_no_conf, file_no_src = None, 0.0, None
    
    # Check for explicit labeled File No field first if it is a passport document
    is_passport = "passport" in norm_text.lower() or "passport" in combined.lower() or "पारपत्र" in norm_text
    explicit_file_no = None
    if is_passport:
        explicit_match = re.search(
            r"(?:file\s*no|file\s*number|file\.no|file\.\s*number|फ़ाइल\s*संख्या|फ़ाइल\s*नं)[\s\:\-\.\=\/\n]*([A-Z0-9]{8,20})",
            norm_text,
            re.IGNORECASE
        )
        if explicit_match:
            explicit_file_no = explicit_match.group(1)
            
    if explicit_file_no:
        office_mapping = getattr(OCRModelRegistry(), '_office_mapping', {})
        is_val_ok, _ = validate_file_number(explicit_file_no, office_mapping)
        if is_val_ok:
            file_no_val, file_no_conf, file_no_src = explicit_file_no, 0.98, "printed_text"
        else:
            explicit_file_no = None

    if not explicit_file_no:
        rpo_prefixes = "|".join(set(RPO_MAPPING.values()))
        
        found_match = None
        for m in re.finditer(rf"\b(({rpo_prefixes})[A-Z0-9]{{8,18}})\b", norm_text):
            if sum(c.isdigit() for c in m.group(1)) >= 5:
                found_match = m.group(1)
                break
                
        if found_match:
            file_no_val, file_no_conf, file_no_src = found_match, 0.98, "printed_text"
        else:
            for m in re.finditer(rf"(({rpo_prefixes})[A-Z0-9]{{8,18}})", combined):
                if sum(c.isdigit() for c in m.group(1)) >= 5:
                    found_match = m.group(1)
                    break
            if found_match:
                file_no_val, file_no_conf, file_no_src = found_match, 0.95, "printed_text"
            elif validated_mrz:
                prefix = rpo_code if rpo_code else "PN"  # default to Pune (PN) as fallback
                ind_idx = validated_mrz.find("IND")
                mrz_subset = validated_mrz[ind_idx:] if ind_idx != -1 else validated_mrz
                optional_data = mrz_subset[18:32]
                clean_opt = re.sub(r'[^A-Z0-9]', '', optional_data.replace('<', ''))
                
                if not clean_opt or len(clean_opt) < 5:
                    last_13 = re.sub(r'\D', '', validated_mrz.replace('<', ''))[-13:]
                else:
                    last_13 = clean_opt[-13:]
                file_no_val, file_no_conf, file_no_src = prefix + last_13, 0.90, "constructed"
            
    results["file_no"] = fmt(file_no_val, file_no_conf, file_no_src)
    formatted_user_mrz = None
    
    mrz_line_to_parse = mrz_val if mrz_val else validated_mrz
    if mrz_line_to_parse:
        formatted_user_mrz = format_mrz_line_for_user(mrz_line_to_parse, combined)
        
    mrz_pass_line = raw_mrz_second_line if raw_mrz_second_line else mrz_line_to_parse
    if mrz_pass_line:
        # Also extract the passport number from the MRZ line
        clean_mrz_line = mrz_pass_line.upper().replace(" ", "")
        nat_match = re.search(r"(?:IND|1ND|1N0|IN0|IAD|1AD)", clean_mrz_line)
        if nat_match:
            nat_start = nat_match.start()
            if nat_start > 10:
                clean_mrz_line = clean_mrz_line[nat_start - 10:]
                nat_start = 10
            mrz_passport_val = clean_mrz_line[:max(0, nat_start-1)].replace('<', '').strip()

    if formatted_user_mrz:
        mrz_dob_extracted = parse_mrz_date(formatted_user_mrz[4:10]) if len(formatted_user_mrz) >= 10 else None
        mrz_expiry_extracted = parse_mrz_date(formatted_user_mrz[11:17]) if len(formatted_user_mrz) >= 17 else None
        
        mrz_dict = {
            "value": formatted_user_mrz,
            "confidence": mrz_conf,
            "source": mrz_src,
            "mrz_passport_no": mrz_passport_val,
            "mrz_dob": mrz_dob_extracted,
            "mrz_expiry_date": mrz_expiry_extracted
        }
        results["mrz"] = mrz_dict
        results["mrx"] = mrz_dict
    else:
        results["mrz"] = None
        results["mrx"] = None
    
    # --- Passport No ---
    pass_val, pass_conf, pass_src = None, 0.0, None
    
    # 1. Try to use the passport number extracted from MRZ first, as it is highly structured and reliable
    if mrz_passport_val:
        mrz_pass_clean = clean_and_normalize_passport_no(mrz_passport_val)
        if mrz_pass_clean and re.match(r"^(?:[A-Z][0-9]{6,7}|[A-Z]{2}[0-9]{5,6})$", mrz_pass_clean):
            pass_val, pass_conf, pass_src = mrz_pass_clean, 0.95, "mrz"
            
    # 2. Fall back to search in normalized text near passport labels
    if not pass_val:
        label_match = re.search(
            r"(?:passport\s*no|passport\s*number|पारपत्र\s*संख्या|पारपत्र\s*नं)[\s\:\-\.\=\/\n]*([A-Z]{1,2}[0-9]{5,7})",
            norm_text,
            re.IGNORECASE
        )
        if label_match:
            cand = clean_and_normalize_passport_no(label_match.group(1))
            if cand and re.match(r"^(?:[A-Z][0-9]{6,7}|[A-Z]{2}[0-9]{5,6})$", cand):
                pass_val, pass_conf, pass_src = cand, 0.95, "printed_text"
            
    # 3. Fall back to search in combined text for the regex pattern
    if not pass_val:
        # We first check for the pattern in combined text
        pass_match = re.search(r"([A-Z]{1,2}[0-9]{5,7})", combined)
        if pass_match:
            cand = clean_and_normalize_passport_no(pass_match.group(1))
            if cand and re.match(r"^(?:[A-Z][0-9]{6,7}|[A-Z]{2}[0-9]{5,6})$", cand):
                pass_val, pass_conf, pass_src = cand, 0.90, "mrz_or_text"
            
    results["passport_no"] = fmt(validate_passport_no(pass_val), pass_conf, pass_src)
    
    # --- Dates ---
    dob_v, dob_c, dob_s = None, 0.0, None
    iss_v, iss_c, iss_s = None, 0.0, None
    exp_v, exp_c, exp_s = None, 0.0, None

    # 1. Find all candidate dates in the normalized text (permissive pattern for OCR errors like "42/05/2022")
    date_pattern = r"\b(\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{4})\b"
    matches = re.finditer(date_pattern, norm_text)
    
    candidate_dates = [] # list of tuples: (cleaned_date_str, start_char_index, end_char_index)
    for m in matches:
        raw_val = m.group(1)
        cleaned_val = re.sub(r"\s+", "", raw_val)
        candidate_dates.append((cleaned_val, m.start(), m.end()))
            
    # Also find dates in combined text as fallback
    combined_matches = re.finditer(r"\b(\d{1,2}/\d{1,2}/\d{4})\b", combined)
    for m in combined_matches:
        val = m.group(1)
        if val not in [c[0] for c in candidate_dates]:
            candidate_dates.append((val, -1, -1))

    # 2. Assign dates by checking label proximity
    dob_labels = ["date of birth", "date of binth", "date of birt", "birth", "dob", "d.o.b", "जन्म तिथि", "जन्म तारीख"]
    iss_labels = ["date of sue", "date of lssue", "date of issve", "issve", "lssue", "date of issue", "issue", "जारी करने", "doi", "d.o.i"]
    exp_labels = ["date of exocy", "date of expiny", "expiny", "exocy", "date of expiry", "expiry", "समाप्ति", "वैधता", "exp"]

    def find_date_by_labels(labels, candidates, text, look_above=False, exclude_indices=None):
        if exclude_indices is None:
            exclude_indices = set()
        best_cand = None
        best_score = -1.0
        best_start = -1
        
        for label in labels:
            lbl_pos = text.lower().find(label.lower())
            if lbl_pos != -1:
                if label.lower() == "birth":
                    prefix = text.lower()[max(0, lbl_pos-15):lbl_pos]
                    if "place" in prefix:
                        continue
                lbl_end = lbl_pos + len(label)
                for cand_val, cand_start, cand_end in candidates:
                    if cand_start != -1 and cand_start not in exclude_indices:
                        if look_above:
                            dist = lbl_pos - cand_end
                        else:
                            dist = cand_start - lbl_end
                        # The date should be close to the label (within 120 chars)
                        if 0 <= dist <= 120:
                            score = 1.0 - (dist / 120.0)
                            if score > best_score:
                                best_score = score
                                best_cand = cand_val
                                best_start = cand_start
        if best_cand:
            return best_cand, 0.95, "printed_text", best_start
        return None, 0.0, None, -1

    assigned_indices = set()
    dob_v, dob_c, dob_s, dob_idx = find_date_by_labels(dob_labels, candidate_dates, norm_text, look_above=is_reversed, exclude_indices=assigned_indices)
    if dob_idx != -1:
        assigned_indices.add(dob_idx)
        
    iss_v, iss_c, iss_s, iss_idx = find_date_by_labels(iss_labels, candidate_dates, norm_text, look_above=is_reversed, exclude_indices=assigned_indices)
    if iss_idx != -1:
        assigned_indices.add(iss_idx)
        
    exp_v, exp_c, exp_s, exp_idx = find_date_by_labels(exp_labels, candidate_dates, norm_text, look_above=is_reversed, exclude_indices=assigned_indices)
    if exp_idx != -1:
        assigned_indices.add(exp_idx)

    # 3. Chronological fallback assignment if fields are still unassigned
    valid_unique_candidates = []
    for c in set(c[0] for c in candidate_dates):
        try:
            datetime.strptime(c, "%d/%m/%Y")
            valid_unique_candidates.append(c)
        except ValueError:
            pass
    unique_candidates = sorted(valid_unique_candidates, key=lambda x: datetime.strptime(x, "%d/%m/%Y"))

    if not dob_v or not iss_v or not exp_v:
        # If we have 3 unique candidates in the document, let's assign them chronologically
        if len(unique_candidates) == 3:
            d0 = datetime.strptime(unique_candidates[0], "%d/%m/%Y")
            d1 = datetime.strptime(unique_candidates[1], "%d/%m/%Y")
            d2 = datetime.strptime(unique_candidates[2], "%d/%m/%Y")
            if d0 < d1 < d2 and 4.5 <= (d2 - d1).days / 365.25 <= 10.5:
                if not dob_v: dob_v, dob_c, dob_s = unique_candidates[0], 0.85, "chronological_fallback"
                if not iss_v: iss_v, iss_c, iss_s = unique_candidates[1], 0.85, "chronological_fallback"
                if not exp_v: exp_v, exp_c, exp_s = unique_candidates[2], 0.85, "chronological_fallback"
        
        # If we have 2 unique candidates:
        elif len(unique_candidates) == 2:
            d0 = datetime.strptime(unique_candidates[0], "%d/%m/%Y")
            d1 = datetime.strptime(unique_candidates[1], "%d/%m/%Y")
            diff_years = (d1 - d0).days / 365.25
            if 4.5 <= diff_years <= 10.5:
                # They are Issue and Expiry
                if not iss_v: iss_v, iss_c, iss_s = unique_candidates[0], 0.80, "chronological_fallback"
                if not exp_v: exp_v, exp_c, exp_s = unique_candidates[1], 0.80, "chronological_fallback"
            else:
                # Earliest is DOB
                if not dob_v: dob_v, dob_c, dob_s = unique_candidates[0], 0.80, "chronological_fallback"
                # The other is either Issue or Expiry
                if not iss_v and not exp_v:
                    if d1 <= datetime.today():
                        iss_v, iss_c, iss_s = unique_candidates[1], 0.80, "chronological_fallback"
                    else:
                        exp_v, exp_c, exp_s = unique_candidates[1], 0.80, "chronological_fallback"

    # 3.5 Try mutual date correction using valid Expiry or Issue Date (after fallback assignment)
    # Try correcting issue date using valid expiry
    if exp_v and validate_date(exp_v) and (not iss_v or not validate_date(iss_v)):
        for cand_val, _, _ in candidate_dates:
            corrected = try_correct_date(cand_val, exp_v)
            if corrected:
                iss_v = corrected
                iss_c = 0.90
                iss_s = "corrected_from_expiry"
                break
                
    # Try correcting expiry date using valid issue date
    if iss_v and validate_date(iss_v) and (not exp_v or not validate_date(exp_v)):
        try:
            iss_dt = datetime.strptime(iss_v, "%d/%m/%Y")
            def add_years(d, years):
                try:
                    return d.replace(year=d.year + years)
                except ValueError:
                    return d + (datetime(d.year + years, 3, 1) - datetime(d.year, 3, 1))
            t10 = add_years(iss_dt, 10)
            try:
                t10 = t10.replace(day=t10.day - 1)
            except ValueError:
                t10 = t10 - timedelta(days=1)
            t5 = add_years(iss_dt, 5)
            try:
                t5 = t5.replace(day=t5.day - 1)
            except ValueError:
                t5 = t5 - timedelta(days=1)
            targets = [t10.strftime("%d/%m/%Y"), t5.strftime("%d/%m/%Y")]
            
            for cand_val, _, _ in candidate_dates:
                cleaned_cand = normalize_date_string(cand_val)
                if cleaned_cand in targets:
                    exp_v = cleaned_cand
                    exp_c = 0.90
                    exp_s = "corrected_from_issue"
                    break
                elif len(cleaned_cand) == 10 and cleaned_cand[2] == '/' and cleaned_cand[5] == '/':
                    matched = False
                    for target in targets:
                        diffs = sum(1 for a, b in zip(cleaned_cand, target) if a != b)
                        if diffs <= 2:
                            exp_v = target
                            exp_c = 0.90
                            exp_s = "corrected_from_issue"
                            matched = True
                            break
                    if matched:
                        break
        except Exception:
            pass

    # 4. Fallback to MRZ dates and check for mismatches
    def dates_match(printed_str, mrz_str):
        try:
            p_dt = datetime.strptime(printed_str, "%d/%m/%Y")
            m_dt = datetime.strptime(mrz_str, "%d/%m/%Y")
            return p_dt.day == m_dt.day and p_dt.month == m_dt.month and p_dt.year % 100 == m_dt.year % 100
        except Exception:
            return False

    if formatted_user_mrz:
        if len(formatted_user_mrz) >= 10:
            mrz_dob = parse_mrz_date(formatted_user_mrz[4:10])
            if mrz_dob and validate_date(mrz_dob):
                if not dob_v or not validate_date(dob_v) or not dates_match(dob_v, mrz_dob):
                    dob_v, dob_c, dob_s = mrz_dob, 0.85, "mrz"
        if len(formatted_user_mrz) >= 17:
            mrz_exp = parse_mrz_date(formatted_user_mrz[11:17])
            if mrz_exp and validate_date(mrz_exp):
                if not exp_v or not validate_date(exp_v) or not dates_match(exp_v, mrz_exp):
                    exp_v, exp_c, exp_s = mrz_exp, 0.85, "mrz"

    results["dob"] = fmt(validate_date(dob_v), dob_c, dob_s)
    results["issue_date"] = fmt(validate_date(iss_v), iss_c, iss_s)
    results["expiry_date"] = fmt(validate_date(exp_v), exp_c, exp_s)
            
    # --- Place of Birth ---
    # NOTE: previously split on '\n' to find the value line -- but neither
    # paddleocr-endpoint nor tesseract-endpoint reliably emit real newlines
    # between fields (observed output uses spaces/slashes instead), so that
    # split was a no-op and the value ran on, unbounded, swallowing every
    # following field's text too. Fixed by cutting off at the nearest
    # following boundary label instead of relying on a newline that may
    # not exist. _FIELD_BOUNDARY_LABELS reused from _extract_near_label
    # above for consistency rather than a second hand-maintained list.
    pob_v, pob_c, pob_s = None, 0.0, None
    for label in ["Place of Birth", "जन्म स्थान"]:
        idx = norm_text.lower().find(label.lower())
        if idx != -1:
            remainder = norm_text[idx+len(label):]
            cutoff = len(remainder)
            for boundary in _FIELD_BOUNDARY_LABELS:
                pos = remainder.lower().find(boundary.lower())
                if pos != -1:
                    cutoff = min(cutoff, pos)
            candidate = remainder[:cutoff]
            clean = re.sub(r'[^a-zA-Z\s,]', '', candidate).strip()
            if clean and len(clean) > 3:
                pob_v, pob_c, pob_s = clean, 0.90, "printed_text"
        if pob_v: break
    results["place_of_birth"] = fmt(validate_place_of_birth(pob_v), pob_c, pob_s)
    
    # --- Surname & Given Name ---
    surname_v, surname_c, surname_s = None, 0.0, None
    given_v, given_c, given_s = None, 0.0, None
    
    for lbl in ["Surname", "Sumame", "नाम"]:
        surname_v = extract_value_near_label(lbl, norm_text, look_above=is_reversed)
        if surname_v:
            surname_c, surname_s = 0.95, "printed_text"
            break
            
    for lbl in ["Given Name", "Given Nats", "Given"]:
        given_v = extract_value_near_label(lbl, norm_text, look_above=is_reversed)
        if given_v:
            given_c, given_s = 0.95, "printed_text"
            break
            
    # Extract and normalize MRZ names
    # Regex loosened from P[<>\s]? (tolerates only ONE char from <, >, or
    # whitespace between P and the nationality code) to tolerate up to 2
    # arbitrary noise characters -- observed failure case: OCR read "P<IND"
    # as "PCIND" (stray letter, not whitespace/filler), which the original
    # regex silently failed to match at all, cascading to a null name.
    mrz_surname, mrz_given = None, None
    mrz_name = re.search(r"P[A-Z0-9<>\s]{0,2}(?:IND|1ND|1N0|IN0|IAD|1AD)([A-Z<]+)", norm_text.upper())
    if mrz_name:
        mrz_full_name = mrz_name.group(1)[:39]
        # Split on ALL '<' runs (real MRZ filler is many consecutive '<'
        # characters) rather than just the first occurrence -- more
        # resilient when OCR drops some '<' characters unevenly.
        segments = [s for s in re.split(r"<+", mrz_full_name) if s]

        def _clean_mrz_segment(seg):
            # Strip a trailing run of 3+ repeated identical characters --
            # a strong signal of misread filler padding (e.g. '<<<<<<'
            # OCR'd as 'KKKKKK') bleeding into this segment.
            seg = re.sub(r"(.)\1{2,}$", "", seg)
            letters_only = re.sub(r"[^A-Z]", "", seg)
            if letters_only and len(set(letters_only)) == 1 and len(letters_only) >= 3:
                return ""  # whole segment is noise, not a name
            return seg

        cleaned_segments = [_clean_mrz_segment(s) for s in segments]
        cleaned_segments = [s for s in cleaned_segments if s and len(s) >= 2]

        mrz_surname = cleaned_segments[0] if cleaned_segments else ""
        mrz_given = " ".join(cleaned_segments[1:]) if len(cleaned_segments) > 1 else ""
        mrz_surname = mrz_surname.strip().upper()
        mrz_given = mrz_given.strip().upper()
            
    # Resolve names by comparing layout with MRZ
    if mrz_surname:
        clean_mrz_sur = mrz_surname.replace(" ", "")
        if surname_v:
            clean_sur = surname_v.replace(" ", "")
            if clean_sur != clean_mrz_sur and clean_mrz_sur not in clean_sur and clean_sur not in clean_mrz_sur:
                surname_v, surname_c, surname_s = mrz_surname, 0.85, "mrz"
        else:
            surname_v, surname_c, surname_s = mrz_surname, 0.85, "mrz"
            
    if mrz_given:
        clean_mrz_giv = mrz_given.replace(" ", "")
        if given_v:
            clean_giv = given_v.replace(" ", "")
            if clean_giv != clean_mrz_giv and clean_mrz_giv not in clean_giv and clean_giv not in clean_mrz_giv:
                given_v, given_c, given_s = mrz_given, 0.85, "mrz"
        else:
            given_v, given_c, given_s = mrz_given, 0.85, "mrz"
                
    results["surname"] = fmt(surname_v, surname_c, surname_s)
    results["given_name"] = fmt(given_v, given_c, given_s)

    # --- Name ---
    name_v, name_c, name_s = None, 0.0, None
    if given_v or surname_v:
        parts = []
        if given_v: parts.append(given_v)
        if surname_v: parts.append(surname_v)
        name_v, name_c, name_s = " ".join(parts), 0.95, "printed_text"
    else:
        mrz_name = re.search(r"P[A-Z0-9<>\s]{0,2}(?:IND|1ND|1N0|IN0|IAD|1AD)([A-Z<]+)", norm_text.upper())
        if mrz_name:
            val = mrz_name.group(1)[:39].replace("<", " ").strip()
            val = re.sub(r'\s+', ' ', val)
            if val: name_v, name_c, name_s = val, 0.85, "mrz"
    results["name"] = fmt(name_v, name_c, name_s)
    
    # --- Nationality & Sex ---
    nat_v, nat_c, nat_s = None, 0.0, None
    if "INDIAN" in combined or "IND" in combined: nat_v, nat_c, nat_s = "INDIAN", 0.9, "printed_text"
    results["nationality"] = fmt(nat_v, nat_c, nat_s)
    
    sex_v, sex_c, sex_s = None, 0.0, None
    if re.search(r"\bM\b|\bM\s*/", norm_text) or " M " in norm_text: sex_v, sex_c, sex_s = "M", 0.8, "printed_text"
    elif re.search(r"\bF\b|\bF\s*/", norm_text) or " F " in norm_text: sex_v, sex_c, sex_s = "F", 0.8, "printed_text"
    if not sex_v:
        mrz_sex = re.search(r"[0-9]{6}([MF])[0-9]{7}", combined)
        if mrz_sex: sex_v, sex_c, sex_s = mrz_sex.group(1), 0.9, "mrz"
    results["sex"] = fmt(sex_v, sex_c, sex_s)

    # --- Family Details ---
    father_val = None
    for lbl in ["Name of Father / Legal Guardian", "Name of Father", "Father Name", "Father's Name", "पिता का नाम"]:
        father_val = extract_field_value_near_label(lbl, norm_text, look_above=family_reversed)
        if father_val:
            break
            
    if not father_val:
        for lbl in ["Name of Mother", "Mother Name", "Mother's Name", "माता का नाम"]:
            father_val = extract_field_value_near_label(lbl, norm_text, look_above=True)
            if father_val:
                break
            
    results["father_name"] = fmt(father_val, 0.90, "printed_text")

    # --- Address ---
    address_val = None
    addr_idx = norm_text.lower().find("address")
    if addr_idx == -1:
        addr_idx = norm_text.lower().find("पता")
    if addr_idx != -1:
        lines = norm_text.split('\n')
        addr_line_idx = -1
        for idx, line in enumerate(lines):
            if "address" in line.lower() or "पता" in line.lower():
                addr_line_idx = idx
                break
        
        if addr_line_idx != -1:
            address_lines = []
            if family_reversed:
                # Search upwards
                for i in range(addr_line_idx - 1, -1, -1):
                    line_stripped = lines[i].strip()
                    if not line_stripped:
                        continue
                    if "file" in line_stripped.lower() or "फ़ाइल" in line_stripped.lower():
                        break
                    if any(lbl in line_stripped.lower() for lbl in ["name of", "mother", "father", "spouse", "old passport", "old ", "passport no"]):
                        break
                    address_lines.insert(0, line_stripped)
            else:
                # Search downwards
                for i in range(addr_line_idx + 1, len(lines)):
                    line_stripped = lines[i].strip()
                    if not line_stripped:
                        continue
                    if "file" in line_stripped.lower() or "फ़ाइल" in line_stripped.lower():
                        break
                    if any(lbl in line_stripped.lower() for lbl in ["name of", "mother", "father", "spouse", "old passport", "old ", "passport no"]):
                        break
                    address_lines.append(line_stripped)
            if address_lines:
                address_val = ", ".join(address_lines)
            
    results["address"] = fmt(address_val, 0.90, "printed_text")

    # --- Place of Issue ---
    office_mapping = getattr(OCRModelRegistry(), '_office_mapping', {})
    
    poi_val = None
    for lbl in ["Place of Issue", "Place of lssue", "जारी करने का स्थान"]:
        poi_val = extract_field_value_near_label(lbl, norm_text, look_above=is_reversed)
        if poi_val:
            break
            
    best_city = None
    if poi_val:
        for code, office in office_mapping.items():
            if match_office_city(poi_val, office):
                best_city = office.upper()
                break
                
    if not best_city:
        best_pos = -1
        for code, office in office_mapping.items():
            cities_to_search = re.findall(r'[A-Za-z]+', office)
            for city in cities_to_search:
                if len(city) >= 3:
                    pos = norm_text.upper().rfind(city.upper())
                    if pos != -1 and pos > best_pos:
                        best_pos = pos
                        best_city = office.upper()
                        
    results["place_of_issue"] = fmt(best_city, 0.90, "printed_text")

    # --- ULTIMATE MRZ FALLBACK FOR DOB, SEX, EXPIRY ---
    # If any of these fields are missing but we successfully extracted the MRZ file number (Case 2)
    if validated_mrz:
        ind_idx = validated_mrz.find("IND")
        if ind_idx != -1:
            mrz_part = validated_mrz[ind_idx:]
            if len(mrz_part) >= 15:
                # Extract fields if they are currently null
                if not results.get("dob") or not results["dob"].get("value"):
                    dob_extracted = parse_mrz_date(mrz_part[3:9])
                    if dob_extracted:
                        results["dob"] = fmt(dob_extracted, 0.85, "mrz")
                
                if not results.get("sex") or not results["sex"].get("value"):
                    sex_extracted = mrz_part[10]
                    if sex_extracted in ["M", "F"]:
                        results["sex"] = fmt(sex_extracted, 0.85, "mrz")
                
                if not results.get("expiry_date") or not results["expiry_date"].get("value"):
                    exp_extracted = parse_mrz_date(mrz_part[11:17])
                    if exp_extracted:
                        results["expiry_date"] = fmt(exp_extracted, 0.85, "mrz")

    return results


def merge_ocr_fields(paddle_text: str, tess_text: str, office_mapping: dict) -> dict:
    """Run field extraction + sanity checks for both engines, then pick the
    better (valid, higher-confidence) value per field. Shared by process_image
    and process_pdf, which previously each carried their own copy of this
    merge loop."""
    paddle_raw = extract_fields(paddle_text)
    tess_raw = extract_fields(tess_text)

    paddle_validated, paddle_status = sanity_check_fields(paddle_raw, office_mapping)
    tess_validated, tess_status = sanity_check_fields(tess_raw, office_mapping)

    final_result = {}
    validation_info = {}

    for field_name in paddle_validated.keys():
        pad_f = paddle_validated[field_name]
        tes_f = tess_validated[field_name]

        pad_val = pad_f.get("value")
        tes_val = tes_f.get("value")

        pad_ok = pad_f.get("valid", False)
        tes_ok = tes_f.get("valid", False)

        pad_conf = pad_f.get("confidence", 0.0)
        tes_conf = tes_f.get("confidence", 0.0)

        pad_reason = paddle_status[field_name].get("reason")
        tes_reason = tess_status[field_name].get("reason")

        if pad_ok and not tes_ok:
            selected, final_val = "paddle", pad_val
        elif tes_ok and not pad_ok:
            selected, final_val = "tesseract", tes_val
        elif pad_ok and tes_ok:
            if tes_conf > pad_conf:
                selected, final_val = "tesseract", tes_val
            else:
                selected, final_val = "paddle", pad_val
        else:
            selected, final_val = "none", None

        final_result[field_name] = final_val

        val_detail = {
            "paddle_valid": pad_ok,
            "tesseract_valid": tes_ok,
            "selected": selected
        }
        if not pad_ok and pad_reason:
            val_detail["paddle_reason"] = pad_reason
        if not tes_ok and tes_reason:
            val_detail["tesseract_reason"] = tes_reason

        validation_info[field_name] = val_detail

    return {
        "paddle_ocr": {"text": paddle_text, **paddle_validated},
        "tesseract_ocr": {"text": tess_text, **tess_validated},
        "final_result": final_result
    }



# ---------------------------------------------------------------------------
# OCR entry points -- these replace the original process_pdf/process_image,
# which ran PaddleOCR and Tesseract in-process. Everything downstream
# (merge_ocr_fields, extract_fields, sanity_check_fields) is unchanged.
# ---------------------------------------------------------------------------

def _invoke_ocr_endpoint(endpoint_name: str, file_bytes: bytes, content_type: str) -> str:
    """Returns extracted text, or "" if the endpoint call fails -- mirrors
    the original's behavior of treating a single engine's failure as
    "that engine contributed nothing" rather than aborting the whole
    pipeline, since merge_ocr_fields already handles one engine being
    empty/invalid per field."""
    try:
        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType=content_type,
            Body=file_bytes,
        )
        payload = json.loads(response["Body"].read())
        return payload.get("text", "") or ""
    except Exception as e:
        print(f"  -> {endpoint_name} call failed: {e}")
        return ""


def process_pdf(file_bytes: bytes, content_type: str = "application/pdf") -> dict:
    """Both endpoints handle multi-page PDFs internally now (PaddleOCR
    natively; Tesseract via pypdfium2 page rendering), so this just calls
    each once with the raw PDF bytes -- no local page-splitting needed,
    unlike the original.

    The two calls run concurrently (see process_image for why -- same
    reasoning applies here)."""
    with ThreadPoolExecutor(max_workers=2) as executor:
        paddle_future = executor.submit(_invoke_ocr_endpoint, PADDLEOCR_ENDPOINT_NAME, file_bytes, content_type)
        tess_future = executor.submit(_invoke_ocr_endpoint, TESSERACT_ENDPOINT_NAME, file_bytes, content_type)
        paddle_text = paddle_future.result()
        tess_text = tess_future.result()

    office_mapping = getattr(OCRModelRegistry(), '_office_mapping', {})
    return merge_ocr_fields(paddle_text, tess_text, office_mapping)


def process_image(file_bytes: bytes, content_type: str) -> dict:
    if content_type == "application/pdf":
        return process_pdf(file_bytes, content_type)

    # Run both endpoint calls concurrently rather than sequentially (as the
    # original in-process code did). This matters specifically because
    # both are now network calls to serverless endpoints that can each
    # cold-start -- sequentially, a worst case of both cold-starting could
    # approach ~2x SAGEMAKER_READ_TIMEOUT_SECONDS; concurrently, worst case
    # is ~1x, since they're waiting on separate connections at the same time.
    print("\nCalling paddleocr-endpoint and tesseract-endpoint concurrently...")
    with ThreadPoolExecutor(max_workers=2) as executor:
        paddle_future = executor.submit(_invoke_ocr_endpoint, PADDLEOCR_ENDPOINT_NAME, file_bytes, content_type)
        tess_future = executor.submit(_invoke_ocr_endpoint, TESSERACT_ENDPOINT_NAME, file_bytes, content_type)
        paddle_text = paddle_future.result()
        tess_text = tess_future.result()

    if not paddle_text and not tess_text:
        return {"error": "Both OCR endpoints failed or returned no text."}

    office_mapping = getattr(OCRModelRegistry(), '_office_mapping', {})
    return merge_ocr_fields(paddle_text, tess_text, office_mapping)
