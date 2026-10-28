# MCT invokes the model/post-processing directly. Avoid importing madmom here:
# its unmaintained Windows extension is replaced by our versioned feature path.
from .typings import AnalysisResult
from .config import HARMONIX_LABELS
from .utils import load_result
