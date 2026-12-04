from enum import Enum


class ModelInstallState(str, Enum):
    QUEUED = "queued"
    PREPARING = "preparing"
    DOWNLOADING = "downloading"
    CONVERTING = "converting"
    COMPILING = "compiling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


ACTIVE_INSTALL_STATES = {
    ModelInstallState.QUEUED,
    ModelInstallState.PREPARING,
    ModelInstallState.DOWNLOADING,
    ModelInstallState.CONVERTING,
    ModelInstallState.COMPILING,
}


def is_terminal_install_state(state):
    try:
        install_state = ModelInstallState(state)
    except ValueError:
        return True

    return install_state not in ACTIVE_INSTALL_STATES
