# Create a virtual environment named 'venv'
python3 -m venv venv

# Activate it (on Mac/Linux)
source venv/bin/activate 
# for CMD venv\Scripts\activate

# Install dependencies
pip install requests


pip freeze > requirements.txt
