import unittest

from sqlalchemy import create_engine, inspect
from database import Base


class SchemaTest(unittest.TestCase):
    def test_fresh_sqlite_schema_can_be_initialized_twice(self):
        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        Base.metadata.create_all(engine)
        inspector = inspect(engine)
        for table in ("portfolio_summary", "capital_metrics"):
            self.assertTrue(any(index["column_names"] == ["scenario", "created_at"]
                                for index in inspector.get_indexes(table)))
