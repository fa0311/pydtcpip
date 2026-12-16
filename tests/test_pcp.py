"""Verify that protected packets are decrypted as their data arrives."""

import asyncio
import os

import pytest

from pydtcpip.dtcp.pcp import read_decrypted_content, read_packet_header
from pydtcpip.errors import DTCPError
from tests.fakes import encrypt_packets


_EXCHANGE_KEY = bytes(range(12))

# Two packets, with the last plaintext length not divisible by the AES block size
_CONTENT = os.urandom(4000 + 1234)


class _PiecewiseReader:
    """Reader that returns at most piece_size bytes per read, like a body arriving in small TCP segments."""

    def __init__(self, data: bytes, piece_size: int) -> None:
        self._data = data
        self._piece_size = piece_size
        self.position = 0

    async def read(self, n: int = -1) -> bytes:
        size = self._piece_size if n < 0 else min(n, self._piece_size)
        piece = self._data[self.position : self.position + size]
        self.position += len(piece)
        return piece

    async def readexactly(self, n: int) -> bytes:
        data = self._data[self.position : self.position + n]
        self.position += len(data)
        if len(data) < n:
            raise asyncio.IncompleteReadError(data, n)
        return data


@pytest.mark.anyio
@pytest.mark.parametrize('piece_size', [1, 7, 16, 1000, 100000])
async def test_content_is_decrypted_in_arriving_pieces(piece_size: int) -> None:
    """Pieces that split AES blocks must decrypt to the same content, without waiting for the whole packet."""

    body = b''.join(encrypt_packets(_CONTENT, _EXCHANGE_KEY, 1, 0x4, 4000))
    reader = _PiecewiseReader(body, piece_size)
    received = bytearray()
    positions: list[int] = []
    while (header := await read_packet_header(reader)) is not None:
        async for cleartext in read_decrypted_content(reader, header, _EXCHANGE_KEY):
            received += cleartext
            positions.append(reader.position)

    assert bytes(received) == _CONTENT
    if piece_size == 1000:
        # The first content arrives after one piece, long before the end of the 4000-byte packet
        assert positions[0] == 14 + 1000


@pytest.mark.anyio
async def test_truncated_packet_is_rejected() -> None:
    """A body that ends within a packet must not be reported as complete."""

    body = encrypt_packets(_CONTENT, _EXCHANGE_KEY, 1, 0x4, 4000)[0]
    reader = _PiecewiseReader(body[:-100], 1000)
    header = await read_packet_header(reader)
    assert header is not None
    with pytest.raises(DTCPError):
        async for _ in read_decrypted_content(reader, header, _EXCHANGE_KEY):
            pass
