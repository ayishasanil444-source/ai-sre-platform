import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import declarative_base, sessionmaker

# Find the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Use Docker's internal database hostname when DB_HOST is provided.
# Otherwise, preserve the existing local DATABASE_URL configuration.
DB_HOST = os.getenv("DB_HOST")

if DB_HOST:
    DATABASE_URL = URL.create(
        drivername="postgresql+psycopg",
        username=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        host=DB_HOST,
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("POSTGRES_DB"),
    )
else:
    DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("Database connection configuration is missing.")

# Connect Python to PostgreSQL
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

# Create database sessions
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for database models
Base = declarative_base()


# Provide a database session to FastAPI
def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
