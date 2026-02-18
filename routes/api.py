from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
from typing import Optional
from database import get_db
from infrastructure.persistence import (
    SQLAlchemyLoanRepository,
    SQLAlchemyRiskScoreRepository,
    SQLAlchemyCapitalPositionRepository
)
from application.use_cases import CalculatePortfolioRisk, RunStressTest, CalculateCapitalRequirements
from models.credit_risk_model import CreditRiskModel
from models.model_registry import ModelRegistry

router = APIRouter()

model_registry = ModelRegistry()
credit_model = CreditRiskModel(model_registry)

class CapitalCalculationRequest(BaseModel):
    tier1_capital: float = Field(..., gt=0, description="Tier 1 capital amount")
    tier2_capital: float = Field(default=0.0, ge=0, description="Tier 2 capital amount")
    scenario: str = Field(default="normal", description="Scenario name")
    use_irb: bool = Field(default=True, description="Use IRB approach")

class StressTestRequest(BaseModel):
    scenario: str = Field(default="severe_recession", description="Stress scenario name")

@router.post("/initialize")
def initialize_system(n_samples: int = 200, db: Session = Depends(get_db)):
    try:
        loan_repo = SQLAlchemyLoanRepository(db)
        
        if loan_repo.count() > 0:
            return {"message": "Loans already exist", "count": loan_repo.count()}
        
        df = credit_model.generate_dummy_data(n_samples)
        
        from domain.entities import Loan
        for _, row in df.iterrows():
            loan = Loan(
                id=None,
                customer_id=row['customer_id'],
                loan_amount=row['loan_amount'],
                income=row['income'],
                credit_score=int(row['credit_score']),
                employment_years=int(row['employment_years']),
                debt_to_income=row['debt_to_income'],
                default_flag=int(row['default_flag']),
                lgd=row['lgd'],
                ead=row['ead'],
                undrawn_commitment=row['undrawn_commitment'],
                collateral_value=row['collateral_value']
            )
            loan_repo.save(loan)
        
        return {"message": f"Created {len(df)} loans", "count": len(df)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/train")
def train_model(db: Session = Depends(get_db)):
    try:
        loan_repo = SQLAlchemyLoanRepository(db)
        loans = loan_repo.get_all()
        
        if not loans:
            raise HTTPException(status_code=400, detail="No loans found. Initialize system first.")
        
        import pandas as pd
        df = pd.DataFrame([{
            'income': l.income,
            'credit_score': l.credit_score,
            'employment_years': l.employment_years,
            'debt_to_income': l.debt_to_income,
            'loan_amount': l.loan_amount,
            'default_flag': l.default_flag
        } for l in loans])
        
        metrics = credit_model.train(df)
        
        return {
            "message": "Model trained successfully",
            "version": credit_model.version,
            "metrics": metrics
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/calculate-risk")
def calculate_risk(db: Session = Depends(get_db)):
    try:
        loan_repo = SQLAlchemyLoanRepository(db)
        risk_score_repo = SQLAlchemyRiskScoreRepository(db)
        
        use_case = CalculatePortfolioRisk(loan_repo, risk_score_repo, credit_model)
        result = use_case.execute()
        
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/stress-test")
def run_stress_test(request: StressTestRequest, db: Session = Depends(get_db)):
    try:
        risk_score_repo = SQLAlchemyRiskScoreRepository(db)
        use_case = RunStressTest(risk_score_repo)
        result = use_case.execute(request.scenario)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/calculate-capital")
def calculate_capital(request: CapitalCalculationRequest, db: Session = Depends(get_db)):
    try:
        risk_score_repo = SQLAlchemyRiskScoreRepository(db)
        capital_repo = SQLAlchemyCapitalPositionRepository(db)
        
        use_case = CalculateCapitalRequirements(risk_score_repo, capital_repo)
        result = use_case.execute(
            request.tier1_capital,
            request.tier2_capital,
            request.scenario,
            request.use_irb
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/dashboard")
def get_dashboard_data(db: Session = Depends(get_db)):
    try:
        from database import CapitalMetrics
        from domain.services.risk_analytics import PortfolioRiskAnalytics
        
        risk_score_repo = SQLAlchemyRiskScoreRepository(db)
        risk_scores = risk_score_repo.get_all()
        
        if not risk_scores:
            return {
                "portfolio": {
                    "total_loans": 0,
                    "total_exposure": 0,
                    "total_expected_loss": 0,
                    "total_unexpected_loss": 0,
                    "avg_pd": 0,
                    "avg_lgd": 0
                },
                "capital": {
                    "normal": {"car": 0, "tier1_ratio": 0, "is_compliant": False, "rwa": 0},
                    "stressed": {"car": 0, "tier1_ratio": 0, "is_compliant": False, "rwa": 0}
                },
                "model_version": None
            }
        
        total_exposure = sum(rs.ead.get_total_exposure() for rs in risk_scores)
        total_el = sum(rs.calculate_expected_loss() for rs in risk_scores)
        total_ul = PortfolioRiskAnalytics.calculate_portfolio_ul_correlated(
            risk_scores, asset_correlation=0.15
        )
        avg_pd = sum(rs.pd.value for rs in risk_scores) / len(risk_scores)
        avg_lgd = sum(rs.lgd.value for rs in risk_scores) / len(risk_scores)
        
        ec_metrics = PortfolioRiskAnalytics.calculate_economic_capital(
            risk_scores, confidence_level=0.999, asset_correlation=0.15
        )
        
        concentration = PortfolioRiskAnalytics.calculate_concentration_metrics(risk_scores)
        
        normal_capital = db.query(CapitalMetrics).filter(
            CapitalMetrics.scenario == "normal"
        ).order_by(CapitalMetrics.created_at.desc()).first()
        
        stressed_capital = db.query(CapitalMetrics).filter(
            CapitalMetrics.scenario.in_(["severe_recession", "recession", "stressed"])
        ).order_by(CapitalMetrics.created_at.desc()).first()
        
        return {
            "portfolio": {
                "total_loans": len(risk_scores),
                "total_exposure": total_exposure,
                "total_expected_loss": total_el,
                "total_unexpected_loss": total_ul,
                "avg_pd": avg_pd,
                "avg_lgd": avg_lgd,
                "economic_capital": ec_metrics,
                "concentration": concentration
            },
            "capital": {
                "normal": {
                    "car": normal_capital.car if normal_capital else 0,
                    "tier1_ratio": normal_capital.tier1_ratio if normal_capital else 0,
                    "is_compliant": bool(normal_capital.is_compliant) if normal_capital else False,
                    "rwa": normal_capital.rwa if normal_capital else 0
                },
                "stressed": {
                    "car": stressed_capital.car if stressed_capital else 0,
                    "tier1_ratio": stressed_capital.tier1_ratio if stressed_capital else 0,
                    "is_compliant": bool(stressed_capital.is_compliant) if stressed_capital else False,
                    "rwa": stressed_capital.rwa if stressed_capital else 0
                }
            },
            "model_version": risk_scores[0].model_version if risk_scores else None
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/model-versions")
def get_model_versions():
    try:
        versions = model_registry.list_versions()
        latest = model_registry.get_latest_version()
        return {
            "versions": versions,
            "latest": latest,
            "current": credit_model.version
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/risk-analytics")
def get_risk_analytics(db: Session = Depends(get_db)):
    """Get advanced risk analytics including UL, EC, and concentration metrics"""
    try:
        from domain.services.risk_analytics import PortfolioRiskAnalytics
        
        risk_score_repo = SQLAlchemyRiskScoreRepository(db)
        risk_scores = risk_score_repo.get_all()
        
        if not risk_scores:
            raise HTTPException(status_code=400, detail="No risk scores found")
        
        el = PortfolioRiskAnalytics.calculate_portfolio_el(risk_scores)
        ul_naive = PortfolioRiskAnalytics.calculate_portfolio_ul_naive(risk_scores)
        ul_correlated = PortfolioRiskAnalytics.calculate_portfolio_ul_correlated(
            risk_scores, asset_correlation=0.15
        )
        
        ec_999 = PortfolioRiskAnalytics.calculate_economic_capital(
            risk_scores, confidence_level=0.999, asset_correlation=0.15
        )
        
        ec_9999 = PortfolioRiskAnalytics.calculate_economic_capital(
            risk_scores, confidence_level=0.9999, asset_correlation=0.15
        )
        
        concentration = PortfolioRiskAnalytics.calculate_concentration_metrics(risk_scores)
        
        marginal_risk = PortfolioRiskAnalytics.calculate_marginal_risk_contribution(
            risk_scores, asset_correlation=0.15
        )
        
        top_contributors = sorted(
            marginal_risk,
            key=lambda x: x['contribution_pct'],
            reverse=True
        )[:10]
        
        return {
            'expected_loss': el,
            'unexpected_loss': {
                'naive': ul_naive,
                'correlated': ul_correlated,
                'diversification_benefit': (ul_naive - ul_correlated) / ul_naive if ul_naive > 0 else 0
            },
            'economic_capital': {
                '99.9%': ec_999,
                '99.99%': ec_9999
            },
            'concentration_metrics': concentration,
            'top_risk_contributors': top_contributors
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
