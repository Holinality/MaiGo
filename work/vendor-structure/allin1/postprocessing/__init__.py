# MCT uses its existing timing path. Functional structure has no madmom
# dependency; avoid importing the legacy DBN extension on Windows.
from .functional import postprocess_functional_structure
