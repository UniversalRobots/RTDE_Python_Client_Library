"""A minimal in-process RTDE server used to test the client without a robot.

It speaks just enough of the RTDE protocol for the client's request/response
commands (protocol version, controller version, output/input setup, start,
pause, read properties) and lets a test push data packages to the client and
inspect the input packages the client sent.
"""

import socket
import struct
import threading
import time

from rtde.rtde import Command
from rtde import serialize

HEADER_FMT = ">HB"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

OUTPUT_RECIPE_ID = 1
INPUT_RECIPE_ID = 2


def wire_format(types):
    """Return the struct format of the values of a recipe with the given types."""
    fmt = ">"
    for data_type in types:
        fmt_char, count = serialize.get_wire_type_format(data_type)
        fmt += fmt_char * count
    return fmt


def flatten(values, types):
    """Flatten a list of field values, expanding VECTOR* fields."""
    flat = []
    for value, data_type in zip(values, types):
        if data_type.startswith("VECTOR"):
            flat.extend(value)
        else:
            flat.append(value)
    return flat


class FakeController(object):
    """RTDE server on 127.0.0.1 serving a single client connection.

    Args:
        variable_types: dict mapping RTDE variable names to wire types; names
            missing from it are answered with ``NOT_FOUND``.
        controller_version: (major, minor, bugfix, build) reported to the client.
        protocol_versions: protocol versions the controller accepts.
        properties: dict mapping property names to (wire type, value), served
            by RTDE_READ_PROPERTIES; missing names are answered with ``NOT_FOUND``.
        inputs_in_use: input variable names answered with ``IN_USE``.
    """

    def __init__(
        self,
        variable_types,
        controller_version=(5, 23, 0, 12345),
        protocol_versions=(1, 2),
        properties=None,
        inputs_in_use=(),
    ):
        self.variable_types = dict(variable_types)
        self.controller_version = controller_version
        self.protocol_versions = protocol_versions
        self.properties = dict(properties or {})
        self.inputs_in_use = set(inputs_in_use)

        self.requested_protocol_versions = []
        self.output_frequency = None
        self.output_types = None
        self.input_types = None
        self.started = False
        self.received_inputs = []
        self.input_received = threading.Event()

        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(1)
        self.port = self._listener.getsockname()[1]
        self._conn = None
        self._connected = threading.Event()
        self._send_lock = threading.Lock()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self.close()
        self._thread.join(timeout=5)

    def close(self):
        """Close the client connection and stop serving."""
        for sock in (self._conn, self._listener):
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()

    def send_data_package(self, values):
        """Send one output data package with ``values`` (one per output field)."""
        payload = struct.pack(">B", OUTPUT_RECIPE_ID) + struct.pack(
            wire_format(self.output_types), *flatten(values, self.output_types)
        )
        self._send(Command.RTDE_DATA_PACKAGE, payload)

    def wait_for_inputs(self, count, timeout=5.0):
        """Block until ``count`` input packages were received; return them."""
        deadline = time.monotonic() + timeout
        while len(self.received_inputs) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError("timed out waiting for input packages")
            self.input_received.wait(remaining)
            self.input_received.clear()
        return self.received_inputs[:count]

    def _send(self, command, payload=b""):
        if not self._connected.wait(5):
            raise AssertionError("no client connected")
        packet = struct.pack(HEADER_FMT, HEADER_SIZE + len(payload), command) + payload
        with self._send_lock:
            self._conn.sendall(packet)

    def _recv_exactly(self, size):
        data = b""
        while len(data) < size:
            chunk = self._conn.recv(size - len(data))
            if not chunk:
                raise EOFError
            data += chunk
        return data

    def _serve(self):
        try:
            self._conn, _ = self._listener.accept()
        except OSError:
            return
        self._connected.set()
        try:
            while True:
                size, command = struct.unpack(
                    HEADER_FMT, self._recv_exactly(HEADER_SIZE)
                )
                payload = self._recv_exactly(size - HEADER_SIZE)
                self._handle(command, payload)
        except (EOFError, OSError):
            pass

    def _handle(self, command, payload):
        if command == Command.RTDE_REQUEST_PROTOCOL_VERSION:
            (version,) = struct.unpack(">H", payload)
            self.requested_protocol_versions.append(version)
            accepted = version in self.protocol_versions
            self._send(command, struct.pack(">B", accepted))
        elif command == Command.RTDE_GET_URCONTROL_VERSION:
            self._send(command, struct.pack(">IIII", *self.controller_version))
        elif command == Command.RTDE_CONTROL_PACKAGE_SETUP_OUTPUTS:
            (self.output_frequency,) = struct.unpack_from(">d", payload)
            names = payload[8:].decode("utf-8").split(",")
            self.output_types = [
                self.variable_types.get(name, "NOT_FOUND") for name in names
            ]
            self._send_recipe(command, OUTPUT_RECIPE_ID, self.output_types)
        elif command == Command.RTDE_CONTROL_PACKAGE_SETUP_INPUTS:
            names = payload.decode("utf-8").split(",")
            self.input_types = [
                (
                    "IN_USE"
                    if name in self.inputs_in_use
                    else self.variable_types.get(name, "NOT_FOUND")
                )
                for name in names
            ]
            self._send_recipe(command, INPUT_RECIPE_ID, self.input_types)
        elif command == Command.RTDE_CONTROL_PACKAGE_START:
            self.started = True
            self._send(command, struct.pack(">B", 1))
        elif command == Command.RTDE_CONTROL_PACKAGE_PAUSE:
            self.started = False
            self._send(command, struct.pack(">B", 1))
        elif command == Command.RTDE_DATA_PACKAGE:
            (recipe_id,) = struct.unpack_from(">B", payload)
            values = struct.unpack(wire_format(self.input_types), payload[1:])
            self.received_inputs.append((recipe_id, values))
            self.input_received.set()
        elif command == Command.RTDE_READ_PROPERTIES:
            self._send_properties(command, payload.decode("utf-8").split(","))

    def _send_recipe(self, command, recipe_id, types):
        self._send(command, struct.pack(">B", recipe_id) + ",".join(types).encode())

    def _send_properties(self, command, names):
        types = []
        values = []
        for name in names:
            if name in self.properties:
                data_type, value = self.properties[name]
                types.append(data_type)
                values.append(value)
            else:
                types.append("NOT_FOUND")
        types_str = ",".join(types).encode("utf-8")
        payload = struct.pack(">H", len(types_str)) + types_str
        if len(values) == len(types):
            payload += struct.pack(wire_format(types), *flatten(values, types))
        self._send(command, payload)
