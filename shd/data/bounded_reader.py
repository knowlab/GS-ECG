"""Read fixed NPY rows into batch-sized buffers without mapping the waveform file.

Normalization and indexing remain in the original FastNpyEcgDataset. Only the
storage access for the large waveform array changes; no new random operations.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from shd.data.patient_subset import PatientIndexedDataset
from shd.data.test_guard import authorize_test_access


class NpyRows:
    def __init__(self,path):
        self.path=str(Path(path))
        authorize_test_access(self.path, caller="shd.data.bounded_reader.NpyRows")
        with open(self.path,"rb") as stream:
            version=np.lib.format.read_magic(stream)
            if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
            elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(stream)
            else:raise ValueError(f"Unsupported NPY header version {version}")
            self.offset=stream.tell()
        if fortran or dtype.hasobject or len(shape)<2:raise ValueError("Require a C-order numeric row array")
        self.shape,self.dtype=shape,dtype
        self.row_bytes=int(np.prod(shape[1:]))*dtype.itemsize
        self.fd=os.open(self.path,os.O_RDONLY)
        if hasattr(os,"posix_fadvise"):
            os.posix_fadvise(self.fd,0,0,os.POSIX_FADV_RANDOM)

    def _read_run(self,start,out):
        view=memoryview(out).cast("B");offset=self.offset+start*self.row_bytes
        while view:
            got=os.preadv(self.fd,[view],offset)
            if got<=0:raise EOFError(f"Short NPY read: {self.path}")
            offset+=got;view=view[got:]

    def __getitem__(self,key):
        scalar=np.isscalar(key)
        if isinstance(key,slice):indices=np.arange(*key.indices(self.shape[0]),dtype=np.int64)
        else:indices=np.asarray([key] if scalar else key,dtype=np.int64)
        if indices.ndim!=1:raise IndexError("One-dimensional row indexing required")
        indices=np.where(indices<0,indices+self.shape[0],indices)
        if np.any((indices<0)|(indices>=self.shape[0])):raise IndexError("NPY row outside array")
        out=np.empty((len(indices),*self.shape[1:]),dtype=self.dtype)
        start=0
        while start<len(indices):
            stop=start+1
            while stop<len(indices) and indices[stop]==indices[stop-1]+1:stop+=1
            self._read_run(int(indices[start]),out[start:stop]);start=stop
        return out[0] if scalar else out

    def close(self):
        if getattr(self,"fd",None) is not None:
            os.close(self.fd);self.fd=None

    def __del__(self):
        try:self.close()
        except OSError:pass


class BoundedPatientDataset(PatientIndexedDataset):
    def _arrays(self):
        if self._w is None:self._w=NpyRows(self._w_path)
        if self._t is None:self._t=np.load(self._t_path,mmap_mode="r")
        if self._l is None:self._l=np.load(self._l_path,mmap_mode="r")
        return self._w,self._t,self._l


def install_bounded_reader():
    from shd.experiments import gs_common
    gs_common.PatientIndexedDataset=BoundedPatientDataset
