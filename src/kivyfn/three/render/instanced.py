"""Kivy callbacks for one instanced node, with private vertex arrays."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from kivy.graphics import Callback
from kivy.graphics import opengl as gl

from kivyfn.three.assets.instanced_mesh import validate_geometry
from kivyfn.three.graphics.gl.core import GL
from kivyfn.three.graphics.gl.instancing import get_instancing

if TYPE_CHECKING:
    from kivyfn.three.assets.instanced_mesh import InstancedMesh3D
    from kivyfn.three.assets.instances import InstanceCollection
    from kivyfn.three.graphics.gl.instancing import Instancing
    from kivyfn.three.render.culling import StageVisibility, ViewRows
    from kivyfn.three.render.stage import RenderStage


def _upload(api, target, name, data, usage=gl.GL_STATIC_DRAW) -> None:
    gl.glBindBuffer(target, name)
    gl.glBufferData(target, data.nbytes, data.tobytes(), usage)
    # Verify storage on allocation only. GL can fail without raising
    # a Python exception, leaving the previous (smaller) buffer bound.
    if api.functions.buffer_size(target) != data.nbytes:
        raise RuntimeError(f"Could not allocate {data.nbytes} GL bytes.")


class TransformBuffer:
    """One dynamic buffer per distinct stream of transforms."""

    def __init__(self) -> None:
        self.users = 0
        self.api: Instancing | None = None
        self.name = 0
        self.capacity = 0
        self.revision = -1

    def release(self) -> None:
        if self.name and self.api is not None and self.api.is_current():
            gl.glDeleteBuffers(1, array("I", [self.name]).tobytes())
        self.name = 0
        self.api = None
        self.capacity = 0
        self.revision = -1

    def prepare(self, api: Instancing) -> None:
        if self.api is api and self.name:
            return
        self.release()
        self.api = api
        self.name = gl.glGenBuffers(1)[0]
        if not self.name:
            raise RuntimeError("Could not allocate instance transforms.")

    def update(self, data: InstanceCollection | ViewRows) -> None:
        if data.revision == self.revision:
            return
        packed = getattr(data, "packed", None)
        rows = data.matrices if packed is None else packed
        start, stop = data.dirty_range
        # A hidden stage can skip multiple commits. In that case the
        # latest range alone would leave older edits missing.
        if self.revision + 1 != data.revision:
            start, stop = 0, len(rows)
        target = gl.GL_ARRAY_BUFFER
        if rows.nbytes > self.capacity:
            _upload(self.api, target, self.name, rows, gl.GL_DYNAMIC_DRAW)
            self.capacity = rows.nbytes
        elif start < stop:
            gl.glBindBuffer(target, self.name)
            chunk = rows[start:stop]
            gl.glBufferSubData(
                target, start * rows.strides[0], chunk.nbytes, chunk.tobytes()
            )
        self.revision = data.revision


class _Buffers:
    """Static geometry for one part, reused by all its stages."""

    def __init__(self) -> None:
        self.api: Instancing | None = None
        self.names = ()
        self.index_count = 0
        self.vertex_count = 0

    def release(self) -> None:
        if self.names and self.api is not None and self.api.is_current():
            gl.glDeleteBuffers(
                len(self.names), array("I", self.names).tobytes()
            )
        self.names = ()
        self.api = None

    def prepare(self, api: Instancing, mesh: InstancedMesh3D) -> None:
        if self.api is api and self.names:
            return
        self.release()
        geometry = mesh.geometry
        validate_geometry(geometry)
        self.api = api
        self.index_count = geometry.index_count
        self.vertex_count = geometry.vertex_count
        self.names = tuple(gl.glGenBuffers(2))
        try:
            if not all(self.names):
                raise RuntimeError("Could not allocate geometry buffers.")
            vertex, index = self.names
            _upload(api, gl.GL_ARRAY_BUFFER, vertex, geometry.vertices)
            if geometry.index_count:
                _upload(
                    api, gl.GL_ELEMENT_ARRAY_BUFFER, index, geometry.indices
                )
        except Exception:
            self.release()
            raise


class InstancedDraw:
    """Wrap the draw in the same material and transform bindings as a Mesh."""

    def __init__(self, source: InstancedMesh3D, stage: RenderStage) -> None:
        self.source = source
        self.stage = stage
        self.callback = Callback(self.draw)
        self.error: Exception | None = None
        other = next(iter(source._draws.values()), None)
        self.buffers = other.buffers if other is not None else _Buffers()
        owner = source.instance_owner
        self.visibility: StageVisibility | None = None
        self._face_arrays = None
        if owner._culling is None:
            if owner._instance_buffer is None:
                owner._instance_buffer = TransformBuffer()
            self.transforms = owner._instance_buffer
            self.transforms.users += 1
        else:
            self.visibility = owner._culling.acquire(stage, source)
            if self.visibility.per_face:
                self._face_arrays = {}
        self._vao = None
        self._key = None
        self._layout = None
        self._flag = -1
        self.fade = bool(
            source.lod_level is not None
            and owner.fade_width
            and stage.is_screen
            and not stage.use_render_id
        )
        self._enabled = False
        source._draws[stage] = self
        self.retry()

    def counts(self) -> tuple[int, int, int, int]:
        if self.error is not None:
            return 0, 0, 0, 0
        if self.visibility is not None:
            return self.visibility.counts(self.source.lod_level)
        n = len(self.source._data.matrices)
        passes = self.stage.target.frame_count if n else 0
        return n, 0, passes, n * passes

    def retry(self) -> None:
        self.error = None
        try:
            if not self._enabled:
                self.stage.acquire_instancing(self)
                self._enabled = True
            self.stage.ask_update()
        except Exception as error:  # noqa: BLE001
            self._fail(error)

    def _fail(self, error: Exception) -> None:
        # Never unwind a Python exception through a Kivy draw callback.
        # A temporarily unbound context also prevents VAO deletion. Keep
        # the name until the next successful bind or explicit teardown.
        self._key = None
        self.error = error
        self.source._report_error(self.stage, error)

    def shader_failed(self, error: Exception) -> None:
        self._enabled = False
        self._fail(error)

    def _release_array(self) -> None:
        if self._face_arrays is not None:
            for vao in self._face_arrays.values():
                vao.close()
            self._face_arrays.clear()
        elif self._vao is not None:
            self._vao.close()
        self._vao = None
        self._key = None

    def close(self) -> None:
        if self.source._draws.get(self.stage) is not self:
            return
        self._release_array()
        del self.source._draws[self.stage]
        if not self.source._draws:
            self.buffers.release()
        if self.visibility is not None:
            self.visibility.remove(self.source)
        else:
            self.transforms.users -= 1
            if not self.transforms.users:
                self.transforms.release()
                self.source.instance_owner._instance_buffer = None
        if self._enabled:
            self.stage.release_instancing(self)
            self._enabled = False

    def _configure(self, api: Instancing, program: int) -> None:
        geometry = self.source.geometry
        self.buffers.prepare(api, self.source)
        self.transforms.prepare(api)
        vertex, index = self.buffers.names
        self._flag = gl.glGetUniformLocation(program, b"kfn_instanced")
        if self._flag < 0:
            raise ValueError("The shader must use the model_mat uniform.")

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vertex)
        offset = 0
        for name, size, _ in geometry.fmt:
            location = gl.glGetAttribLocation(program, name)
            if location >= 0:
                gl.glEnableVertexAttribArray(location)
                gl.glVertexAttribPointer(
                    location,
                    size,
                    gl.GL_FLOAT,
                    False,
                    geometry.stride * 4,
                    offset,
                )
            elif name == b"v_pos":
                raise ValueError("The shader must use the v_pos attribute.")
            offset += size * 4

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.transforms.name)
        fading = self.fade and self.stage.lod_fade_active
        stride = 52 if fading else 48
        for row in range(3):
            name = f"kfn_row{row}".encode()
            location = gl.glGetAttribLocation(program, name)
            if location < 0:
                raise ValueError(f"Missing instance attribute {name!r}.")
            gl.glEnableVertexAttribArray(location)
            gl.glVertexAttribPointer(
                location, 4, gl.GL_FLOAT, False, stride, row * 16
            )
            self._vao.set_divisor(location, 1)
        if fading:
            location = gl.glGetAttribLocation(program, b"kfn_fade")
            if location < 0:
                raise ValueError("Missing LOD fade attribute.")
            gl.glEnableVertexAttribArray(location)
            gl.glVertexAttribPointer(location, 1, gl.GL_FLOAT, False, 52, 48)
            self._vao.set_divisor(location, 1)
        if geometry.index_count:
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, index)

    def draw(self, *_) -> None:
        if self.error is not None:
            return
        try:
            data = self.source._data
            if self.visibility is not None:
                data = self.visibility.current(self.source.lod_level)
                self.transforms = data.buffer
            count = len(data.matrices)
            if not count:
                return
            api = get_instancing()
            program = GL.get_int(gl.GL_CURRENT_PROGRAM)
            if not program or not self.stage.program.success:
                raise RuntimeError("No active shader for the instanced draw.")
            shader = self.stage.program
            key = (
                api,
                program,
                self.stage.shader_revision,
                shader.vs,
                shader.fs,
            )
            if self._key != key or self._layout is not self.buffers.names:
                self._release_array()
            # Each face can select different rows. The transform buffer
            # bound to the row attributes is part of the VAO's state.
            if self._face_arrays is not None:
                self._vao = self._face_arrays.get(self.transforms)
            configure = self._vao is None
            if configure:
                self._vao = api.create_vertex_array()
                if self._face_arrays is not None:
                    self._face_arrays[self.transforms] = self._vao
            with self._vao.bind():
                if configure:
                    self._configure(api, program)
                    self._layout = self.buffers.names
                    self._key = key
                self.transforms.update(data)
                fading = self.fade and self.stage.lod_fade_active
                gl.glUniform1i(self._flag, 2 if fading else 1)
                try:
                    if self.buffers.index_count:
                        self._vao.draw_elements(
                            gl.GL_TRIANGLES,
                            self.buffers.index_count,
                            gl.GL_UNSIGNED_SHORT,
                            0,
                            count,
                        )
                    else:
                        self._vao.draw_arrays(
                            gl.GL_TRIANGLES,
                            0,
                            self.buffers.vertex_count,
                            count,
                        )
                finally:
                    if api.is_current():
                        gl.glUniform1i(self._flag, 0)
        except Exception as error:  # noqa: BLE001
            self._fail(error)
