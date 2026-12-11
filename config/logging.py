
import logging
import sys

from service.temporary_images import ASSET_PATH


class TemporaryAssetAccessFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and len(record.args) == 5:
            path = record.args[2]
            if isinstance(path, str) and path.startswith(f"{ASSET_PATH}/"):
                return False
        return True


class TemporaryAssetClientFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return f"{ASSET_PATH}/" not in record.getMessage()


def setup_logging() -> None:
    """Настраивает логирование приложения."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)-8s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    logging.getLogger("uvicorn.access").addFilter(TemporaryAssetAccessFilter())
    logging.getLogger("httpx").addFilter(TemporaryAssetClientFilter())
