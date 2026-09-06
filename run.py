import subprocess
import sys

if sys.platform == "win32":
    subprocess.run([sys.executable, "app.py"], check=True)
else:
    subprocess.run([sys.executable, "app.py"], check=True)