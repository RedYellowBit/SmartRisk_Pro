from abc import ABC, abstractmethod
from typing import List, Optional
from domain.entities import Loan, RiskScore, CapitalPosition

class LoanRepository(ABC):
    @abstractmethod
    def get_all(self) -> List[Loan]:
        pass
    
    @abstractmethod
    def get_by_id(self, loan_id: int) -> Optional[Loan]:
        pass
    
    @abstractmethod
    def save(self, loan: Loan) -> Loan:
        pass
    
    @abstractmethod
    def count(self) -> int:
        pass

class RiskScoreRepository(ABC):
    @abstractmethod
    def get_all(self) -> List[RiskScore]:
        pass
    
    @abstractmethod
    def get_by_loan_id(self, loan_id: int) -> Optional[RiskScore]:
        pass
    
    @abstractmethod
    def save(self, risk_score: RiskScore) -> RiskScore:
        pass
    
    @abstractmethod
    def save_batch(self, risk_scores: List[RiskScore]) -> None:
        pass
    
    @abstractmethod
    def get_latest_by_model_version(self, model_version: str) -> List[RiskScore]:
        pass

class CapitalPositionRepository(ABC):
    @abstractmethod
    def save(self, position: CapitalPosition) -> CapitalPosition:
        pass
    
    @abstractmethod
    def get_latest_by_scenario(self, scenario: str) -> Optional[CapitalPosition]:
        pass
