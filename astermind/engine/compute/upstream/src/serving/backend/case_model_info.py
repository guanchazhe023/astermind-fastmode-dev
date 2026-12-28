"""Case-scoped hardware inputs for local scheduler construction."""
import threading


class HardwareInputs:
    """Parse each distinct hardware document once for this startup only."""
    def __init__(self):
        self.lock = threading.Lock()
        self.documents = {}

    def load(self, path):
        import yaml
        # Use the same text decoding as HWSpec(path). A changed file gets
        # a new entry, even if its pathname and size are unchanged.
        text = path.read_text()
        with self.lock:
            if text not in self.documents:
                cfg = yaml.safe_load(text)
                if not isinstance(cfg, dict):
                    return path  # retain the original loader's validation error
                self.documents[text] = cfg
            return self.documents[text]
