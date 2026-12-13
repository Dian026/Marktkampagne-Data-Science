
from app.database import Base, engine
from app import models_db


def create_tables():
    """Create the database tables defined in models_db.py."""
    Base.metadata.create_all(bind=engine)
    print("MySQL tables created successfully (if they did not exist).")


if __name__ == "__main__":
    create_tables()
