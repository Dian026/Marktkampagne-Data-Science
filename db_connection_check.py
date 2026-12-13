
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.database import engine


def check_mysql_connection():

    print("MySQL-Verbindung wird geprüft...")

    try:
        with engine.connect() as connection:

            result = connection.execute(
                text("SELECT VERSION()")
            )

            mysql_version = result.scalar_one()

            print("MySQL-Verbindung erfolgreich!")
            print(f"MySQL-Version: {mysql_version}")

            return True

    except SQLAlchemyError as error:

        print("MySQL-Verbindung fehlgeschlagen!")
        print(f"Fehlerdetails: {error}")

        return False


if __name__ == "__main__":
    check_mysql_connection()
