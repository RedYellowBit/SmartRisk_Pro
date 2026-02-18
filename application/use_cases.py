from typing import Dict, List
from datetime import datetime
from domain.repositories import LoanRepository, RiskScoreRepository, CapitalPositionRepository
from domain.entities import RiskScore, CapitalPosition
from domain.value_objects import ProbabilityOfDefault, LossGivenDefault, ExposureAtDefault
from domain.services.stress_engine import StressEngine, MacroScenario
from domain.services.capital_calculator import BaselIIICalculator
from models.credit_risk_model import CreditRiskModel
import pandas as pd

class CalculatePortfolioRisk:
    def __init__(
        self,
        loan_repo: LoanRepository,
        risk_score_repo: RiskScoreRepository,
        model: CreditRiskModel
    ):
        self.loan_repo = loan_repo
        self.risk_score_repo = risk_score_repo
        self.model = model
    
    def execute(self) -> Dict:
        if not self.model.is_trained:
            raise ValueError("Model must be trained before calculating risk scores")
        
        loans = self.loan_repo.get_all()
        if not loans:
            raise ValueError("No loans found in portfolio")
        
        df = pd.DataFrame([{
            'id': loan.id,
            'income': loan.income,
            'credit_score': loan.credit_score,
            'employment_years': loan.employment_years,
            'debt_to_income': loan.debt_to_income,
            'loan_amount': loan.loan_amount,
            'lgd': loan.lgd,
            'ead': loan.ead,
            'undrawn_commitment': loan.undrawn_commitment,
            'downturn_lgd': getattr(loan, 'downturn_lgd', loan.lgd * 1.15)
        } for loan in loans])
        
        pd_values = self.model.predict_pd(df)
        
        risk_scores = []
        for i, row in df.iterrows():
            risk_score = RiskScore(
                id=None,
                loan_id=row['id'],
                pd=ProbabilityOfDefault(float(pd_values[i])),
                lgd=LossGivenDefault(row['lgd'], row['downturn_lgd']),
                ead=ExposureAtDefault(row['ead'], row['undrawn_commitment']),
                model_version=self.model.version,
                calculation_date=datetime.now()
            )
            risk_scores.append(risk_score)
        
        self.risk_score_repo.save_batch(risk_scores)
        
        total_exposure = sum(rs.ead.get_total_exposure() for rs in risk_scores)
        total_el = sum(rs.calculate_expected_loss() for rs in risk_scores)
        
        return {
            'total_loans': len(risk_scores),
            'total_exposure': total_exposure,
            'total_expected_loss': total_el,
            'model_version': self.model.version,
            'calculation_date': datetime.now().isoformat()
        }

class RunStressTest:
    def __init__(self, risk_score_repo: RiskScoreRepository):
        self.risk_score_repo = risk_score_repo
    
    def execute(self, scenario_name: str = "severe_recession") -> Dict:
        risk_scores = self.risk_score_repo.get_all()
        if not risk_scores:
            raise ValueError("No risk scores found. Calculate portfolio risk first.")
        
        if scenario_name == "severe_recession":
            scenario = StressEngine.get_recession_scenario()
        elif scenario_name == "moderate_stress":
            scenario = StressEngine.get_moderate_stress_scenario()
        elif scenario_name == "stagflation":
            scenario = StressEngine.get_stagflation_scenario()
        else:
            scenario = StressEngine.get_baseline_scenario()
        
        stressed_results = StressEngine.apply_scenario(risk_scores, scenario)
        aggregated = StressEngine.aggregate_stress_results(stressed_results)
        
        from domain.services.risk_analytics import PortfolioRiskAnalytics
        
        normal_ec = PortfolioRiskAnalytics.calculate_economic_capital(
            risk_scores, confidence_level=0.999, asset_correlation=0.15, stressed=False
        )
        stressed_ec = PortfolioRiskAnalytics.calculate_economic_capital(
            risk_scores, confidence_level=0.999, asset_correlation=0.20, stressed=True
        )
        
        return {
            'scenario': scenario.name,
            'scenario_parameters': {
                'unemployment_rate': scenario.unemployment_rate,
                'gdp_growth': scenario.gdp_growth,
                'interest_rate_change': scenario.interest_rate_change,
                'house_price_change': scenario.house_price_change,
                'equity_market_decline': scenario.equity_market_decline,
                'corporate_spread_widening': scenario.corporate_spread_widening,
                'vix_level': scenario.vix_level
            },
            'results': aggregated,
            'economic_capital': {
                'normal': normal_ec,
                'stressed': stressed_ec,
                'ec_increase': stressed_ec['economic_capital'] - normal_ec['economic_capital'],
                'ec_increase_pct': ((stressed_ec['economic_capital'] / normal_ec['economic_capital']) - 1) * 100 if normal_ec['economic_capital'] > 0 else 0
            },
            'loan_details': stressed_results[:10]
        }

class CalculateCapitalRequirements:
    def __init__(
        self,
        risk_score_repo: RiskScoreRepository,
        capital_repo: CapitalPositionRepository
    ):
        self.risk_score_repo = risk_score_repo
        self.capital_repo = capital_repo
    
    def execute(
        self,
        tier1_capital: float,
        tier2_capital: float,
        scenario: str = "normal",
        use_irb: bool = True
    ) -> Dict:
        risk_scores = self.risk_score_repo.get_all()
        if not risk_scores:
            raise ValueError("No risk scores found. Calculate portfolio risk first.")
        
        from domain.services.risk_analytics import PortfolioRiskAnalytics
        
        position, rwa_details = BaselIIICalculator.calculate_capital_position(
            risk_scores,
            tier1_capital,
            tier2_capital,
            scenario,
            use_irb
        )
        
        self.capital_repo.save(position)
        
        required = BaselIIICalculator.calculate_required_capital(
            position.total_rwa,
            include_buffers=True,
            countercyclical_buffer=0.0,
            gsib_buffer=0.01 if tier1_capital > 100000000 else 0.0
        )
        
        stressed = scenario != "normal"
        ec_metrics = PortfolioRiskAnalytics.calculate_economic_capital(
            risk_scores,
            confidence_level=0.999,
            asset_correlation=0.15,
            stressed=stressed
        )
        
        concentration = PortfolioRiskAnalytics.calculate_concentration_metrics(risk_scores)
        
        total_exposure = sum(rs.ead.get_total_exposure() for rs in risk_scores)
        leverage = BaselIIICalculator.calculate_leverage_ratio(tier1_capital, total_exposure)
        
        return {
            'scenario': scenario,
            'calculation_method': 'irb' if use_irb else 'standardized',
            'total_rwa': position.total_rwa,
            'tier1_capital': position.tier1_capital,
            'tier2_capital': position.tier2_capital,
            'total_capital': position.get_total_capital(),
            'car': position.get_car(),
            'tier1_ratio': position.get_tier1_ratio(),
            'is_compliant': position.is_compliant(),
            'capital_shortfall': position.capital_shortfall(),
            'required_capital': required,
            'economic_capital': ec_metrics,
            'concentration_metrics': concentration,
            'leverage_ratio': leverage,
            'calculation_date': position.calculation_date.isoformat(),
            'rwa_sample': rwa_details.get('details', [])[:5]
        }
