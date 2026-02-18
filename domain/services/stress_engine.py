from dataclasses import dataclass
from typing import List, Dict
from domain.entities import RiskScore
from domain.value_objects import ProbabilityOfDefault, LossGivenDefault, ExposureAtDefault

@dataclass
class MacroScenario:
    """
    Macroeconomic scenario for stress testing.
    Based on Federal Reserve CCAR/DFAST framework.
    """
    name: str
    unemployment_rate: float
    gdp_growth: float
    interest_rate_change: float
    house_price_change: float
    equity_market_decline: float = 0.0
    corporate_spread_widening: float = 0.0
    vix_level: float = 20.0
    
    def get_pd_multiplier(self) -> float:
        """
        Calculate PD shock multiplier based on macro variables.
        Uses empirical relationships from historical crises.
        """
        base = 1.0
        
        unemployment_shock = (self.unemployment_rate - 4.5) * 0.12
        base += unemployment_shock
        
        gdp_shock = max(-self.gdp_growth - 2.0, 0) * 0.08
        base += gdp_shock
        
        rate_shock = max(self.interest_rate_change, 0) * 0.05
        base += rate_shock
        
        spread_shock = (self.corporate_spread_widening / 100) * 0.03
        base += spread_shock
        
        return max(base, 1.0)
    
    def get_lgd_multiplier(self) -> float:
        """
        Calculate LGD shock multiplier.
        LGD increases in downturns due to:
        - Lower collateral values
        - Longer workout periods
        - Higher workout costs
        """
        base = 1.0
        
        house_price_shock = max(-self.house_price_change, 0) * 0.02
        base += house_price_shock
        
        unemployment_shock = (self.unemployment_rate - 4.5) * 0.025
        base += unemployment_shock
        
        equity_shock = max(-self.equity_market_decline, 0) * 0.01
        base += equity_shock
        
        return min(max(base, 1.0), 1.8)
    
    def get_ead_utilization_increase(self) -> float:
        """
        Calculate EAD utilization increase.
        Credit lines get drawn down during stress.
        """
        base = 0.0
        
        unemployment_shock = (self.unemployment_rate - 4.5) * 0.04
        base += unemployment_shock
        
        gdp_shock = max(-self.gdp_growth, 0) * 0.03
        base += gdp_shock
        
        vix_shock = (self.vix_level - 20.0) / 100
        base += vix_shock
        
        return min(max(base, 0), 0.75)

class StressEngine:
    @staticmethod
    def get_baseline_scenario() -> MacroScenario:
        return MacroScenario(
            name="baseline",
            unemployment_rate=4.5,
            gdp_growth=2.5,
            interest_rate_change=0.0,
            house_price_change=3.0
        )
    
    @staticmethod
    def get_recession_scenario() -> MacroScenario:
        """
        Severe recession scenario based on 2008-2009 financial crisis.
        Calibrated to historical stress test scenarios (CCAR/DFAST).
        """
        return MacroScenario(
            name="severe_recession",
            unemployment_rate=10.5,
            gdp_growth=-5.5,
            interest_rate_change=2.5,
            house_price_change=-25.0,
            equity_market_decline=-40.0,
            corporate_spread_widening=350,
            vix_level=65.0
        )
    
    @staticmethod
    def get_moderate_stress_scenario() -> MacroScenario:
        """Moderate adverse scenario"""
        return MacroScenario(
            name="moderate_stress",
            unemployment_rate=7.5,
            gdp_growth=-2.0,
            interest_rate_change=1.5,
            house_price_change=-12.0,
            equity_market_decline=-20.0,
            corporate_spread_widening=200,
            vix_level=40.0
        )
    
    @staticmethod
    def get_stagflation_scenario() -> MacroScenario:
        """Stagflation scenario: high inflation + low growth"""
        return MacroScenario(
            name="stagflation",
            unemployment_rate=8.0,
            gdp_growth=-1.0,
            interest_rate_change=4.0,
            house_price_change=-8.0,
            equity_market_decline=-15.0,
            corporate_spread_widening=250,
            vix_level=45.0
        )
    
    @staticmethod
    def apply_scenario(risk_scores: List[RiskScore], scenario: MacroScenario) -> List[Dict]:
        pd_mult = scenario.get_pd_multiplier()
        lgd_mult = scenario.get_lgd_multiplier()
        ead_util_increase = scenario.get_ead_utilization_increase()
        
        stressed_results = []
        
        for rs in risk_scores:
            stressed_pd = rs.pd.stressed(pd_mult)
            
            stressed_lgd_value = min(rs.lgd.value * lgd_mult, 1.0)
            stressed_lgd = LossGivenDefault(stressed_lgd_value)
            
            stressed_ead = rs.ead.stressed(ead_util_increase)
            
            from domain.value_objects import ExpectedLoss
            normal_el = ExpectedLoss(rs.pd, rs.lgd, rs.ead).calculate()
            stressed_el = ExpectedLoss(stressed_pd, stressed_lgd, stressed_ead).calculate()
            
            stressed_results.append({
                'loan_id': rs.loan_id,
                'normal_pd': rs.pd.value,
                'stressed_pd': stressed_pd.value,
                'normal_lgd': rs.lgd.value,
                'stressed_lgd': stressed_lgd.value,
                'normal_ead': rs.ead.get_total_exposure(),
                'stressed_ead': stressed_ead.get_total_exposure(),
                'normal_el': normal_el,
                'stressed_el': stressed_el,
                'el_increase': stressed_el - normal_el
            })
        
        return stressed_results
    
    @staticmethod
    def aggregate_stress_results(stressed_results: List[Dict]) -> Dict:
        total_normal_el = sum(r['normal_el'] for r in stressed_results)
        total_stressed_el = sum(r['stressed_el'] for r in stressed_results)
        total_normal_ead = sum(r['normal_ead'] for r in stressed_results)
        total_stressed_ead = sum(r['stressed_ead'] for r in stressed_results)
        
        return {
            'total_normal_exposure': total_normal_ead,
            'total_stressed_exposure': total_stressed_ead,
            'total_normal_el': total_normal_el,
            'total_stressed_el': total_stressed_el,
            'el_increase': total_stressed_el - total_normal_el,
            'el_increase_pct': ((total_stressed_el / total_normal_el) - 1) * 100 if total_normal_el > 0 else 0,
            'exposure_change_pct': ((total_stressed_ead / total_normal_ead) - 1) * 100 if total_normal_ead > 0 else 0
        }
