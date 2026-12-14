# Extracted computational definitions for the final manuscript.
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np
FORMAT_BYTES = {1: 4, 2: 4, 3: 2, 5: 4, 6: 8, 7: 3, 8: 1}

@dataclass(frozen=True)
class SegyGeometry:
    first_inline: int
    last_inline: int
    first_crossline: int
    last_crossline: int
    inline_count: int
    crossline_count: int
    sample_count: int
    sample_interval_us: int
    delay_ms: int
    format_code: int
    trace_count: int
    trace_size_bytes: int

    @property
    def times_ms(self) -> np.ndarray:
        step_ms = self.sample_interval_us / 1000.0
        return self.delay_ms + np.arange(self.sample_count, dtype=np.float32) * step_ms

@dataclass(frozen=True)
class InlineSection:
    inline: int
    crosslines: np.ndarray
    x: np.ndarray
    y: np.ndarray
    amplitudes: np.ndarray
    times_ms: np.ndarray

class RegularSegyVolume:
    """Read an inline-major, fixed-length Petrel SEG-Y using NumPy memmap."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._first_trace_offset = 3600
        with self.path.open('rb') as handle:
            handle.seek(3200)
            binary = handle.read(400)
        if len(binary) != 400:
            raise ValueError(f'Not a SEG-Y file: {self.path}')
        sample_interval = struct.unpack_from('>H', binary, 16)[0]
        sample_count = struct.unpack_from('>H', binary, 20)[0]
        format_code = struct.unpack_from('>H', binary, 24)[0]
        extended_headers = struct.unpack_from('>h', binary, 304)[0]
        if extended_headers > 0:
            self._first_trace_offset += extended_headers * 3200
        if format_code != 5:
            raise ValueError(f'This workflow expects IEEE float32 SEG-Y (format 5), found {format_code}')
        bytes_per_sample = FORMAT_BYTES[format_code]
        trace_size = 240 + sample_count * bytes_per_sample
        payload = self.path.stat().st_size - self._first_trace_offset
        trace_count, remainder = divmod(payload, trace_size)
        if remainder:
            raise ValueError(f'SEG-Y has {remainder} trailing bytes; traces are not fixed length')
        first = self._read_header(0, trace_size)
        second = self._read_header(1, trace_size)
        last = self._read_header(trace_count - 1, trace_size)
        first_inline = self._i32(first, 188)
        first_crossline = self._i32(first, 192)
        second_inline = self._i32(second, 188)
        second_crossline = self._i32(second, 192)
        last_inline = self._i32(last, 188)
        last_crossline = self._i32(last, 192)
        if second_inline != first_inline or second_crossline != first_crossline + 1:
            raise ValueError('SEG-Y is not in the expected inline-major regular order')
        crossline_count = last_crossline - first_crossline + 1
        inline_count = last_inline - first_inline + 1
        if inline_count * crossline_count != trace_count:
            raise ValueError('Header ranges do not form a complete regular inline/crossline grid')
        delay_ms = self._i16(first, 108)
        trace_samples = self._u16(first, 114)
        trace_interval = self._u16(first, 116)
        if trace_samples != sample_count or trace_interval != sample_interval:
            raise ValueError('Binary and first-trace sampling headers disagree')
        self.geometry = SegyGeometry(first_inline=first_inline, last_inline=last_inline, first_crossline=first_crossline, last_crossline=last_crossline, inline_count=inline_count, crossline_count=crossline_count, sample_count=sample_count, sample_interval_us=sample_interval, delay_ms=delay_ms, format_code=format_code, trace_count=trace_count, trace_size_bytes=trace_size)
        trace_dtype = np.dtype([('header', 'u1', 240), ('samples', '>f4', sample_count)])
        self._traces = np.memmap(self.path, dtype=trace_dtype, mode='r', offset=self._first_trace_offset, shape=(trace_count,))

    @staticmethod
    def _i16(header: bytes, offset: int) -> int:
        return struct.unpack_from('>h', header, offset)[0]

    @staticmethod
    def _u16(header: bytes, offset: int) -> int:
        return struct.unpack_from('>H', header, offset)[0]

    @staticmethod
    def _i32(header: bytes, offset: int) -> int:
        return struct.unpack_from('>i', header, offset)[0]

    def _read_header(self, index: int, trace_size: int) -> bytes:
        with self.path.open('rb') as handle:
            handle.seek(self._first_trace_offset + index * trace_size)
            return handle.read(240)

    @staticmethod
    def _header_i16(headers: np.ndarray, offset: int) -> np.ndarray:
        return headers[:, offset:offset + 2].copy().view('>i2').reshape(-1)

    @staticmethod
    def _header_i32(headers: np.ndarray, offset: int) -> np.ndarray:
        return headers[:, offset:offset + 4].copy().view('>i4').reshape(-1)

    def read_inline(self, inline: int) -> InlineSection:
        geometry = self.geometry
        if not geometry.first_inline <= inline <= geometry.last_inline:
            raise IndexError(f'Inline {inline} outside {geometry.first_inline}-{geometry.last_inline}')
        inline_index = inline - geometry.first_inline
        start = inline_index * geometry.crossline_count
        stop = start + geometry.crossline_count
        records = self._traces[start:stop]
        headers = records['header']
        crosslines = self._header_i32(headers, 192).astype(np.int32)
        found_inline = self._header_i32(headers, 188)
        if np.any(found_inline != inline):
            raise ValueError(f'Non-regular trace order encountered in Inline {inline}')
        scalar = self._header_i16(headers, 70).astype(np.float64)
        raw_x = self._header_i32(headers, 180).astype(np.float64)
        raw_y = self._header_i32(headers, 184).astype(np.float64)
        divisor = np.where(scalar < 0, np.abs(scalar), 1.0)
        multiplier = np.where(scalar > 0, scalar, 1.0)
        x = raw_x * multiplier / divisor
        y = raw_y * multiplier / divisor
        amplitudes = np.asarray(records['samples'], dtype=np.float32)
        return InlineSection(inline=inline, crosslines=crosslines, x=x, y=y, amplitudes=amplitudes, times_ms=geometry.times_ms)
