import os
import tempfile

# Tests never read the real password file; login is off unless a test turns it on.
os.environ["FNOLAB_AUTH_FILE"] = os.path.join(tempfile.mkdtemp(prefix="fnolab-auth-"), "auth.json")
