import bcrypt


class PasswordHasher:
    def __init__(self, rounds: int = 12) -> None:
        self._rounds = rounds

    def hash(self, password: str) -> str:
        pwd_bytes = password.encode("utf-8")
        salt = bcrypt.gensalt(rounds=self._rounds)
        hashed = bcrypt.hashpw(pwd_bytes, salt)
        return hashed.decode("utf-8")

    def verify(self, password: str, hashed: str) -> bool:
        pwd_bytes = password.encode("utf-8")
        hashed_bytes = hashed.encode("utf-8")
        return bcrypt.checkpw(pwd_bytes, hashed_bytes)

    def needs_rehash(self, hashed: str) -> bool:
        try:
            return bcrypt.checkpw(b"", hashed.encode("utf-8")) is False or len(hashed) < 60
        except Exception:
            return True


class PasslibHasher:
    def __init__(self, scheme: str = "bcrypt") -> None:
        import passlib.hash
        if scheme == "bcrypt":
            self._hash_obj = passlib.hash.bcrypt
        elif scheme == "argon2":
            self._hash_obj = passlib.hash.argon2
        else:
            raise ValueError(f"Unsupported scheme: {scheme}")
        self._scheme = scheme

    def hash(self, password: str) -> str:
        return self._hash_obj.hash(password)

    def verify(self, password: str, hashed: str) -> bool:
        try:
            return self._hash_obj.verify(password, hashed)
        except ValueError:
            return False

    def needs_rehash(self, hashed: str) -> bool:
        try:
            return self._hash_obj.needs_update(hashed)
        except ValueError:
            return True
