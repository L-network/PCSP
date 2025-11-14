from dataclasses import dataclass, field
from typing import Dict


@dataclass
class LinkProfile:
    RTT_ms: float = 0.1  # LAN default
    bw_gbps: float = 1.0


@dataclass
class PlatformConsts:
    # Round constants per operator
    alpha: int = 1      # per linear layer (batched Beaver open)
    rho: int = 2        # ReLU
    sigma: int = 1      # Sigmoid front-end (excl. 2*T*Rdiv)
    Rdiv: int = 1       # per Newton step
    R0: int = 0         # setup/teardown constant rounds

    # Byte coefficients per element
    alpha_b: float = 1.0
    rho_b: float = 1.0
    sigma_b: float = 1.0
    Bdiv_b: float = 2.0
    B0: float = 0.0

    # Optional MAC/audit overhead (as multiplicative factor on bytes)
    mac_on: bool = False
    mac_factor: float = 1.02  # +2% default


@dataclass
class NetArch:
    input_dim: int = 8
    width: int = 16
    output_dim: int = 1
    stage: str = "linear+relu+sigmoid"  # linear | linear+relu | linear+relu+sigmoid


@dataclass
class Config:
    # Fixed-point / field
    d: int = 16
    ell: int = 64

    # Newton steps for Div/Sigmoid
    T: int = 4

    # Approximator config (placeholder)
    lut_cfg: Dict = field(default_factory=lambda: {"range": [-8.0, 8.0], "degree": 3})

    # Network + batch
    net: NetArch = field(default_factory=NetArch)
    batch: int = 64

    # Link + platform constants (for accounting)
    link_profile: LinkProfile = field(default_factory=LinkProfile)
    platform_consts: PlatformConsts = field(default_factory=PlatformConsts)

    @property
    def s_bytes(self) -> int:
        return self.ell // 8
