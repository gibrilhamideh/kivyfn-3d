"""Public capability snapshots for the current Kivy graphics context."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GraphicsCapabilities:
    """Query again on the graphics thread after the context is recreated."""

    backend: str
    version: str
    instancing_path: str | None = None
    max_vertex_attribs: int = 0
    reason: str | None = None

    @property
    def supports_instancing(self) -> bool:
        return self.instancing_path is not None

    def require_instancing(self) -> None:
        """Raise synchronously if this snapshot lacks hardware instancing."""
        if not self.supports_instancing:
            raise GraphicsCapabilityError(
                "instancing", self, self.reason or "Instancing is unavailable."
            )


class GraphicsCapabilityError(RuntimeError):
    """A required graphics feature is unavailable to the current caller."""

    def __init__(
        self, feature: str, capabilities: GraphicsCapabilities, reason: str
    ) -> None:
        self.feature = feature
        self.capabilities = capabilities
        self.backend = capabilities.backend
        self.reason = reason
        super().__init__(f"{feature} unavailable on {self.backend}. {reason}")


def get_graphics_capabilities() -> GraphicsCapabilities:
    """Inspect the live context without allocating buffers or drawing."""
    from .gl.instancing import _probe

    return _probe()[0]
