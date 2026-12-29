from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, ForeignKey, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime

SQLALCHEMY_DATABASE_URL = "sqlite:///./smartrisk.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Loan(Base):
    __tablename__ = "loans"
    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String, nullable=False, index=True)
    loan_amount = Column(Float, nullable=False)
    income = Column(Float, nullable=False)
    credit_score = Column(Integer, nullable=False)
    employment_years = Column(Integer, nullable=False)
    debt_to_income = Column(Float, nullable=False)
    default_flag = Column(Integer, nullable=False)
    lgd = Column(Float, nullable=False)
    ead = Column(Float, nullable=False)
    undrawn_commitment = Column(Float, default=0.0)
    collateral_value = Column(Float, default=0.0)
    downturn_lgd = Column(Float)
    
    risk_scores = relationship("RiskScore", back_populates="loan")

class RiskScore(Base):
    __tablename__ = "risk_scores"
    __table_args__ = (
        Index('idx_loan_model_date', 'loan_id', 'model_version', 'created_at'),
    )
    
    id = Column(Integer, primary_key=True, index=True)
    loan_id = Column(Integer, ForeignKey('loans.id'), nullable=False)
    pd = Column(Float, nullable=False)
    lgd = Column(Float, nullable=False)
    ead = Column(Float, nullable=False)
    expected_loss = Column(Float, nullable=False)
    model_version = Column(String, nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    loan = relationship("Loan", back_populates="risk_scores")

class PortfolioSummary(Base):
    __tablename__ = "portfolio_summary"
    __table_args__ = (
        Index('idx_portfolio_scenario_date', 'scenario', 'created_at'),
    )
    
    id = Column(Integer, primary_key=True, index=True)
    total_exposure = Column(Float, nullable=False)
    total_expected_loss = Column(Float, nullable=False)
    stressed_expected_loss = Column(Float, default=0.0)
    scenario = Column(String, nullable=False, index=True)
    model_version = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

class CapitalMetrics(Base):
    __tablename__ = "capital_metrics"
    __table_args__ = (
        Index('idx_capital_scenario_date', 'scenario', 'created_at'),
    )
    
    id = Column(Integer, primary_key=True, index=True)
    rwa = Column(Float, nullable=False)
    tier1_capital = Column(Float, nullable=False)
    tier2_capital = Column(Float, default=0.0)
    total_capital = Column(Float, nullable=False)
    car = Column(Float, nullable=False)
    tier1_ratio = Column(Float, nullable=False)
    is_compliant = Column(Integer, nullable=False)
    scenario = Column(String, nullable=False, index=True)
    calculation_method = Column(String, default='irb')
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
