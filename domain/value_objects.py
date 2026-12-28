from dataclasses import dataclass
from typing import Optional
from math import sqrt, isfinite

@dataclass(frozen=True)
class ProbabilityOfDefault:
    value: float
    rating_grade: Optional[str] = None
    
    def __post_init__(self):
        if not 0 <= self.value <= 1:
            raise ValueError(f"PD must be between 0 and 1, got {self.value}")
    
    def stressed(self, shock_factor: float) -> 'ProbabilityOfDefault':
        stressed_value = min(self.value * shock_factor, 1.0)
        return ProbabilityOfDefault(stressed_value, self.rating_grade)
    
    def get_rating_grade(self) -> str:
        if self.rating_grade:
            return self.rating_grade
        
        if self.value < 0.0002:
            return "AAA"
        elif self.value < 0.0005:
            return "AA"
        elif self.value < 0.001:
            return "A"
        elif self.value < 0.005:
            return "BBB"
        elif self.value < 0.02:
            return "BB"
        elif self.value < 0.05:
            return "B"
        elif self.value < 0.15:
            return "CCC"
        else:
            return "D"

@dataclass(frozen=True)
class LossGivenDefault:
    value: float
    downturn_value: Optional[float] = None
    recovery_rate: Optional[float] = None
    collateral_coverage: float = 0.0
    seniority: str = "senior_unsecured"
    
    def __post_init__(self):
        if not 0 <= self.value <= 1:
            raise ValueError(f"LGD must be between 0 and 1, got {self.value}")
        if self.downturn_value is not None and not 0 <= self.downturn_value <= 1:
            raise ValueError(f"Downturn LGD must be between 0 and 1, got {self.downturn_value}")
    
    def get_stressed(self) -> float:
        if self.downturn_value is not None:
            return self.downturn_value
        
        stress_multiplier = 1.25 if self.seniority == "subordinated" else 1.15
        return min(self.value * stress_multiplier, 1.0)
    
    def get_recovery_rate(self) -> float:
        if self.recovery_rate is not None:
            return self.recovery_rate
        return 1.0 - self.value

@dataclass(frozen=True)
class ExposureAtDefault:
    value: float
    undrawn_commitment: float = 0.0
    credit_conversion_factor: float = 0.75
    
    def __post_init__(self):
        if not isfinite(self.undrawn_commitment) or self.undrawn_commitment < 0:
            raise ValueError("Undrawn commitment must be finite and non-negative")
        if not 0 <= self.credit_conversion_factor <= 1:
            raise ValueError("Conversion factor must lie in [0,1]")
        if not isfinite(self.value) or self.value < 0:
            raise ValueError(f"EAD must be non-negative, got {self.value}")
    
    def get_total_exposure(self) -> float:
        return self.value + (self.undrawn_commitment * self.credit_conversion_factor)
    
    def stressed(self, utilization_increase: float = 0.15) -> 'ExposureAtDefault':
        stressed_ccf = min(self.credit_conversion_factor * (1 + utilization_increase), 1.0)
        return ExposureAtDefault(
            self.value,
            self.undrawn_commitment,
            stressed_ccf
        )

@dataclass(frozen=True)
class ExpectedLoss:
    pd: ProbabilityOfDefault
    lgd: LossGivenDefault
    ead: ExposureAtDefault
    
    def calculate(self, use_downturn_lgd: bool = False) -> float:
        lgd_value = self.lgd.get_stressed() if use_downturn_lgd else self.lgd.value
        ead_value = self.ead.get_total_exposure()
        return self.pd.value * lgd_value * ead_value

@dataclass(frozen=True)
class UnexpectedLoss:
    """
    Unexpected Loss (UL) represents the volatility of credit losses.
    UL = sqrt(Var(Loss)) where Var(Loss) = EAD^2 * [PD * LGD^2 * (1-PD) + PD * (1-PD) * E[LGD]^2]
    Simplified: UL ≈ EAD * LGD * sqrt(PD * (1-PD))
    """
    pd: ProbabilityOfDefault
    lgd: LossGivenDefault
    ead: ExposureAtDefault
    
    def calculate(self, use_downturn_lgd: bool = False) -> float:
        lgd_value = self.lgd.get_stressed() if use_downturn_lgd else self.lgd.value
        ead_value = self.ead.get_total_exposure()
        
        pd_variance = self.pd.value * (1 - self.pd.value)
        
        ul = ead_value * lgd_value * sqrt(pd_variance)
        return ul
    
    def calculate_var_99_9(self, use_downturn_lgd: bool = False) -> float:
        """Calculate 99.9% VaR (Value at Risk) - approximation"""
        el = ExpectedLoss(self.pd, self.lgd, self.ead).calculate(use_downturn_lgd)
        ul = self.calculate(use_downturn_lgd)
        
        z_score = 3.09
        var_99_9 = el + z_score * ul
        return var_99_9

@dataclass(frozen=True)
class PortfolioCorrelation:
    """
    Portfolio correlation structure for credit risk.
    Uses single-factor model: R_i = sqrt(ρ) * Z + sqrt(1-ρ) * ε_i
    """
    asset_correlation: float
    systematic_factor: float = 0.0
    
    def __post_init__(self):
        if not 0 <= self.asset_correlation <= 1:
            raise ValueError(f"Correlation must be between 0 and 1, got {self.asset_correlation}")
    
    def get_diversification_benefit(self, n_exposures: int) -> float:
        """
        Calculate diversification benefit.
        For large portfolios: sqrt(ρ + (1-ρ)/n)
        """
        if n_exposures <= 1:
            return 1.0
        
        diversified_vol = sqrt(
            self.asset_correlation + (1 - self.asset_correlation) / n_exposures
        )
        return diversified_vol

@dataclass(frozen=True)
class RatingGrade:
    grade: str
    pd_lower: float
    pd_upper: float
    
    def contains(self, pd: ProbabilityOfDefault) -> bool:
        return self.pd_lower <= pd.value < self.pd_upper
    
    @staticmethod
    def get_rating_scale():
        """Standard S&P rating scale with PD ranges"""
        return [
            RatingGrade("AAA", 0.0, 0.0002),
            RatingGrade("AA+", 0.0002, 0.0003),
            RatingGrade("AA", 0.0003, 0.0004),
            RatingGrade("AA-", 0.0004, 0.0005),
            RatingGrade("A+", 0.0005, 0.0007),
            RatingGrade("A", 0.0007, 0.001),
            RatingGrade("A-", 0.001, 0.0015),
            RatingGrade("BBB+", 0.0015, 0.0025),
            RatingGrade("BBB", 0.0025, 0.004),
            RatingGrade("BBB-", 0.004, 0.006),
            RatingGrade("BB+", 0.006, 0.01),
            RatingGrade("BB", 0.01, 0.015),
            RatingGrade("BB-", 0.015, 0.025),
            RatingGrade("B+", 0.025, 0.04),
            RatingGrade("B", 0.04, 0.07),
            RatingGrade("B-", 0.07, 0.12),
            RatingGrade("CCC+", 0.12, 0.20),
            RatingGrade("CCC", 0.20, 0.35),
            RatingGrade("CCC-", 0.35, 0.50),
            RatingGrade("CC", 0.50, 0.75),
            RatingGrade("C", 0.75, 0.95),
            RatingGrade("D", 0.95, 1.0),
        ]
