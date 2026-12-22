"""State and reporting shared by the advanced-package couplings."""


class PackageCoupling:
    """Base of the lake, reach, and multi-aquifer well couplings.

    Parameters
    ----------
    logger : object, optional
        Logger used to report where a package is only partly differentiated.
    """

    def __init__(self, logger=None):
        self.logger = logger
        self._warned = set()

    def _warn(self, message: str) -> None:
        if self.logger is not None:
            self.logger.warning(message)
