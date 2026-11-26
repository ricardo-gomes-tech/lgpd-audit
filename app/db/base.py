"""Base declarativa do SQLAlchemy."""

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Metadados compartilhados pelos modelos e pelo Alembic."""
