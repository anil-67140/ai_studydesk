"""Users, private plans and chat memory in PostgreSQL or SQLite."""
import builtins, hashlib, hmac, os
from sqlalchemy import String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session
from app.schemas import StudyPlan

class Base(DeclarativeBase): pass

class User(Base):
    __tablename__ = "users"
    name: Mapped[str] = mapped_column(String(50), primary_key=True)
    password: Mapped[str] = mapped_column(String(200))

class Item(Base):
    __tablename__ = "items"
    id: Mapped[int] = mapped_column(primary_key=True)
    user: Mapped[str] = mapped_column(String(50), index=True)
    kind: Mapped[str] = mapped_column(String(10))
    body: Mapped[str] = mapped_column(Text)

def _hash(password: str, salt: bytes) -> str:
    return salt.hex() + ":" + hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()

class Store:
    def __init__(self, url: str):
        self.engine = create_engine(url)
        Base.metadata.create_all(self.engine)

    def register(self, name: str, password: str) -> bool:
        with Session(self.engine) as db:
            if db.get(User, name):
                return False
            db.add(User(name=name, password=_hash(password, os.urandom(16)))); db.commit()
            return True

    def verify(self, name: str, password: str) -> bool:
        with Session(self.engine) as db:
            user = db.get(User, name)
            return bool(user) and hmac.compare_digest(user.password, _hash(password, bytes.fromhex(user.password.split(":")[0])))

    def _add(self, user, kind, body):
        with Session(self.engine) as db:
            db.add(Item(user=user, kind=kind, body=body)); db.commit()

    def _last(self, user, kind, n) -> "builtins.list":
        query = select(Item.body).where(Item.user == user, Item.kind == kind).order_by(Item.id.desc()).limit(n)
        with Session(self.engine) as db:
            return list(reversed(db.scalars(query).all()))

    def save(self, plan: StudyPlan, user: str = "local"):
        self._add(user, "plan", plan.model_dump_json())

    def list(self, user: str = "local") -> list[StudyPlan]:
        return [StudyPlan.model_validate_json(b) for b in self._last(user, "plan", 50)]

    def remember(self, user: str, message: str):
        self._add(user, "chat", message)

    def history(self, user: str) -> "builtins.list[str]":
        return self._last(user, "chat", 4)
