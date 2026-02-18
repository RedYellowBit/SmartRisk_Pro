from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from domain.value_objects import ProbabilityOfDefault, LossGivenDefault, ExposureAtDefault, ExpectedLoss

@dataclass
class Loan:
    id: int
    customer_id: str
    loan_amount: float
    income: float
    credit_score: int
    employment_years: int
    debt_to_income: float
    default_flag: int
    lgd: float
    ead: float
    undrawn_commitment: float = 0.0
    collateral_value: float = 0.0
    origination_date: Optional[datetime] = None
    maturity_date: Optional[datetime] = None
    
    def validate(self):
        if not 300 <= self.credit_score <= 850:
            raise ValueError(f"Invalid credit score: {self.credit_score}")
        if self.debt_to_income < 0 or self.debt_to_income > 1:
            raise ValueError(f"Invalid DTI: {self.debt_to_income}")
        if self.loan_amount <= 0:
            raise ValueError(f"Invalid loan amount: {self.loan_amount}")
        if self.income <= 0:
            raise ValueError(f"Invalid income: {self.income}")

@dataclass
class RiskScore:
    id: Optional[int]
    loan_id: int
    pd: ProbabilityOfDefault
    lgd: LossGivenDefault
    ead: ExposureAtDefault
    model_version: str
    calculation_date: datetime
    
    def calculate_expected_loss(self, stressed: bool = False) -> float:
        el = ExpectedLoss(self.pd, self.lgd, self.ead)
        return el.calculate(use_downturn_lgd=stressed)
    
    def calculate_rwa_irb(self, maturity: float = 2.5, correlation: Optional[float] = None) -> float:
        from math import sqrt, exp
        from scipy.stats import norm
        
        if correlation is None:
            correlation = (0.12 * (1 - exp(-50 * self.pd.value)) / (1 - exp(-50)) +
                          0.24 * (1 - (1 - exp(-50 * self.pd.value)) / (1 - exp(-50))))
        
        b = (0.11852 - 0.05478 * log(self.pd.value)) ** 2
        maturity_adjustment = (1 + (maturity - 2.5) * b) / (1 - 1.5 * b)
        
        k = (self.lgd.value * norm.cdf(
            (norm.ppf(self.pd.value) + sqrt(correlation) * norm.ppf(0.999)) / sqrt(1 - correlation)
        ) - self.pd.value * self.lgd.value) * maturity_adjustment
        
        rwa = k * 12.5 * self.ead.get_total_exposure()
        return max(rwa, 0)

@dataclass
class CapitalPosition:
    tier1_capital: float
    tier2_capital: float
    total_rwa: float
    scenario: str
    calculation_date: datetime
    
    def get_total_capital(self) -> float:
        return self.tier1_capital + self.tier2_capital
    
    def get_car(self) -> float:
        return self.get_total_capital() / self.total_rwa if self.total_rwa > 0 else 0
    
    def get_tier1_ratio(self) -> float:
        return self.tier1_capital / self.total_rwa if self.total_rwa > 0 else 0
    
    def is_compliant(self, min_car: float = 0.08, min_tier1: float = 0.045) -> bool:
        return self.get_car() >= min_car and self.get_tier1_ratio() >= min_tier1
    
    def capital_shortfall(self, min_car: float = 0.08) -> float:
        required_capital = self.total_rwa * min_car
        return max(required_capital - self.get_total_capital(), 0)

def log(x):
    from math import log as math_log
    return math_log(max(x, 1e-10))
