"""Potential/actualization balance (Ξ-calc). Spec: .spec/balance.spec.md.

    from fracton.balance import balance_reading          # v2: weight-free, P + A = H(next)
    from fracton.balance.legacy import pa_ratio_v1        # v1: frozen, for lineage only
"""
from .decomposition import BALANCE_VERSION, BalanceReading, balance_reading, build_stencil

__all__ = ["balance_reading", "build_stencil", "BalanceReading", "BALANCE_VERSION"]
