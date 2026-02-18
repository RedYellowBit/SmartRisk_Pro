from typing import List, Optional
from sqlalchemy.orm import Session
from datetime import datetime
from domain.entities import Loan, RiskScore, CapitalPosition
from domain.repositories import LoanRepository, RiskScoreRepository, CapitalPositionRepository
from domain.value_objects import ProbabilityOfDefault, LossGivenDefault, ExposureAtDefault
from database import Loan as LoanModel, RiskScore as RiskScoreModel, CapitalMetrics

class SQLAlchemyLoanRepository(LoanRepository):
    def __init__(self, db: Session):
        self.db = db
    
    def get_all(self) -> List[Loan]:
        models = self.db.query(LoanModel).all()
        return [self._to_entity(m) for m in models]
    
    def get_by_id(self, loan_id: int) -> Optional[Loan]:
        model = self.db.query(LoanModel).filter(LoanModel.id == loan_id).first()
        return self._to_entity(model) if model else None
    
    def save(self, loan: Loan) -> Loan:
        loan.validate()
        model = self._to_model(loan)
        self.db.add(model)
        self.db.commit()
        self.db.refresh(model)
        return self._to_entity(model)
    
    def count(self) -> int:
        return self.db.query(LoanModel).count()
    
    def _to_entity(self, model: LoanModel) -> Loan:
        return Loan(
            id=model.id,
            customer_id=model.customer_id,
            loan_amount=model.loan_amount,
            income=model.income,
            credit_score=model.credit_score,
            employment_years=model.employment_years,
            debt_to_income=model.debt_to_income,
            default_flag=model.default_flag,
            lgd=model.lgd,
            ead=model.ead,
            undrawn_commitment=getattr(model, 'undrawn_commitment', 0.0),
            collateral_value=getattr(model, 'collateral_value', 0.0)
        )
    
    def _to_model(self, entity: Loan) -> LoanModel:
        return LoanModel(
            id=entity.id if entity.id else None,
            customer_id=entity.customer_id,
            loan_amount=entity.loan_amount,
            income=entity.income,
            credit_score=entity.credit_score,
            employment_years=entity.employment_years,
            debt_to_income=entity.debt_to_income,
            default_flag=entity.default_flag,
            lgd=entity.lgd,
            ead=entity.ead
        )

class SQLAlchemyRiskScoreRepository(RiskScoreRepository):
    def __init__(self, db: Session):
        self.db = db
    
    def get_all(self) -> List[RiskScore]:
        models = self.db.query(RiskScoreModel).all()
        return [self._to_entity(m) for m in models]
    
    def get_by_loan_id(self, loan_id: int) -> Optional[RiskScore]:
        model = self.db.query(RiskScoreModel).filter(
            RiskScoreModel.loan_id == loan_id
        ).order_by(RiskScoreModel.created_at.desc()).first()
        return self._to_entity(model) if model else None
    
    def save(self, risk_score: RiskScore) -> RiskScore:
        model = self._to_model(risk_score)
        self.db.add(model)
        self.db.commit()
        self.db.refresh(model)
        return self._to_entity(model)
    
    def save_batch(self, risk_scores: List[RiskScore]) -> None:
        models = [self._to_model(rs) for rs in risk_scores]
        self.db.bulk_save_objects(models)
        self.db.commit()
    
    def get_latest_by_model_version(self, model_version: str) -> List[RiskScore]:
        models = self.db.query(RiskScoreModel).filter(
            RiskScoreModel.model_version == model_version
        ).all()
        return [self._to_entity(m) for m in models]
    
    def _to_entity(self, model: RiskScoreModel) -> RiskScore:
        return RiskScore(
            id=model.id,
            loan_id=model.loan_id,
            pd=ProbabilityOfDefault(model.pd),
            lgd=LossGivenDefault(model.lgd, getattr(model, 'downturn_lgd', None)),
            ead=ExposureAtDefault(model.ead),
            model_version=getattr(model, 'model_version', 'v1.0'),
            calculation_date=model.created_at
        )
    
    def _to_model(self, entity: RiskScore) -> RiskScoreModel:
        return RiskScoreModel(
            loan_id=entity.loan_id,
            pd=entity.pd.value,
            lgd=entity.lgd.value,
            ead=entity.ead.value,
            expected_loss=entity.calculate_expected_loss(),
            model_version=entity.model_version,
            created_at=entity.calculation_date
        )

class SQLAlchemyCapitalPositionRepository(CapitalPositionRepository):
    def __init__(self, db: Session):
        self.db = db
    
    def save(self, position: CapitalPosition) -> CapitalPosition:
        model = CapitalMetrics(
            rwa=position.total_rwa,
            tier1_capital=position.tier1_capital,
            total_capital=position.get_total_capital(),
            car=position.get_car(),
            tier1_ratio=position.get_tier1_ratio(),
            is_compliant=1 if position.is_compliant() else 0,
            scenario=position.scenario,
            created_at=position.calculation_date
        )
        self.db.add(model)
        self.db.commit()
        return position
    
    def get_latest_by_scenario(self, scenario: str) -> Optional[CapitalPosition]:
        model = self.db.query(CapitalMetrics).filter(
            CapitalMetrics.scenario == scenario
        ).order_by(CapitalMetrics.created_at.desc()).first()
        
        if not model:
            return None
        
        return CapitalPosition(
            tier1_capital=model.tier1_capital,
            tier2_capital=model.total_capital - model.tier1_capital,
            total_rwa=model.rwa,
            scenario=model.scenario,
            calculation_date=model.created_at
        )
