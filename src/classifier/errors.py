"""Public classifier exceptions."""


class ClassifierError(RuntimeError):
    """The face classifier could not initialize or run."""


class ArtifactError(ClassifierError):
    """A required local artifact could not be read or verified."""


class ModelLoadError(ClassifierError):
    """The ML runtime, configuration, or checkpoint could not be initialized."""


class InferenceError(ClassifierError):
    """The processor or model failed or returned invalid output."""
