from pathlib import Path

path = Path(__file__).parent.parent.parent.parent / "authentication" / "client_credentials.txt"

def read_client_credentials(path: Path):
    """
    Reads a text file containing lines starting with 'client ID:' and 
    'client secret:' and returns the values as a tuple (client_id, client_secret).
    Whitespace after the colon is ignored.
    """
    client_id = None
    client_secret = None
    
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.lower().startswith("client id:"):
                client_id = line.split(":", 1)[1].strip()
            elif line.lower().startswith("client secret:"):
                client_secret = line.split(":", 1)[1].strip()
    
    if client_id is None or client_secret is None:
        raise ValueError("File must contain both 'client ID:' and 'client secret:' lines.")
    
    return client_id, client_secret

client_id, client_secret = read_client_credentials(path)
pass