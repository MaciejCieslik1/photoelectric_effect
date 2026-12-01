class PhotoelectricError(Exception):
	pass


class InvalidMetalError(PhotoelectricError, ValueError):
	pass


class InvalidSimulationParameterError(PhotoelectricError, ValueError):
	pass