"""Training-only v1_tier mechanisms: ICTPD (prototype surprise) and ECSR (repair).

Both modules are stripped from the deployment state dict; ``models/model.py`` only
constructs them for training arms that enable them.  Run2 v2 variants live in
``ictpd_v2.py`` / ``ecsr_v2.py`` and keep the same ``ictpd.`` / ``ecsr.`` prefixes.
"""

from .ecsr import ECSR
from .ecsr_v2 import ECSR_V2_MODES, ECSRV2
from .ecsr_v3 import MODES as ECSR_V3_MODES
from .ecsr_v3 import ECSRV3
from .ecsr_v4 import MODES as ECSR_V4_MODES
from .ecsr_v4 import ECSRV4
from .ecsr_v5 import MODES as ECSR_V5_MODES
from .ecsr_v5 import ECSRV5
from .ictpd import ICTPD
from .ictpd_v2 import MODES as ICTPD_V2_MODES
from .ictpd_v2 import ICTPDV2
from .ictpd_v3 import MODES as ICTPD_V3_MODES
from .ictpd_v3 import ICTPDV3
from .ictpd_v4 import MODES as ICTPD_V4_MODES
from .ictpd_v4 import ICTPDV4
from .ictpd_v5 import MODES as ICTPD_V5_MODES
from .ictpd_v5 import ICTPDV5

__all__ = [
    "ECSR", "ECSRV2", "ECSR_V2_MODES", "ECSRV3", "ECSR_V3_MODES",
    "ECSRV4", "ECSR_V4_MODES",
    "ECSRV5", "ECSR_V5_MODES",
    "ICTPD", "ICTPDV2", "ICTPD_V2_MODES", "ICTPDV3", "ICTPD_V3_MODES",
    "ICTPDV4", "ICTPD_V4_MODES",
    "ICTPDV5", "ICTPD_V5_MODES",
]
