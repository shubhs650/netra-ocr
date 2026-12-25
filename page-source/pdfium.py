# SPDX-License-Identifier: Apache-2.0
"""The few functions of PDFium that the page source needs, called through ctypes.

The library itself comes with the Python package pypdfium2. Importing that package takes longer than
drawing a page, since it declares all of PDFium's functions, so this file declares its own.
"""

import ctypes
import os
import sys
from ctypes import POINTER, c_char_p, c_double, c_float, c_int, c_uint, c_ulong, c_void_p

GREY_BITMAP, COLOR_BITMAP = 1, 2  # FPDFBitmap_Gray and FPDFBitmap_BGR
WITH_ANNOTATIONS = 1  # FPDF_ANNOT
TEXT, IMAGE, FORM = 1, 3, 5  # kinds of objects on a page
INVISIBLE = 3  # FPDF_TEXTRENDERMODE_INVISIBLE

ERRORS = {
    2: "the file can't be read",
    3: "it isn't a PDF, or it is damaged",
    4: "it needs a password, or another one",
    5: "its kind of encryption isn't supported",
    6: "a page is missing or damaged",
}


class PdfiumError(Exception):
    pass


class Rect(ctypes.Structure):
    _fields_ = [(side, c_float) for side in ("left", "top", "right", "bottom")]


class Matrix(ctypes.Structure):
    """Moves a point to (a x + c y + e, b x + d y + f)."""

    _fields_ = [(name, c_float) for name in "abcdef"]


class ImageFacts(ctypes.Structure):
    _fields_ = [
        ("width", c_uint), ("height", c_uint), ("dpi_across", c_float), ("dpi_down", c_float),
        ("bits_per_pixel", c_uint), ("colorspace", c_int), ("mark", c_int),
    ]


FUNCTIONS = {
    "FPDF_InitLibrary": (None,),
    "FPDF_GetLastError": (c_ulong,),
    "FPDF_LoadDocument": (c_void_p, c_char_p, c_char_p),
    "FPDF_CloseDocument": (None, c_void_p),
    "FPDF_GetPageCount": (c_int, c_void_p),
    "FPDF_LoadPage": (c_void_p, c_void_p, c_int),
    "FPDF_ClosePage": (None, c_void_p),
    "FPDF_GetPageWidthF": (c_float, c_void_p),
    "FPDF_GetPageHeightF": (c_float, c_void_p),
    "FPDF_GetPageBoundingBox": (c_int, c_void_p, POINTER(Rect)),
    "FPDF_PageToDevice": (
        *(c_int, c_void_p, c_int, c_int, c_int, c_int, c_int, c_double, c_double),
        *(POINTER(c_int), POINTER(c_int)),
    ),
    "FPDFBitmap_CreateEx": (c_void_p, c_int, c_int, c_int, c_void_p, c_int),
    "FPDFBitmap_Destroy": (None, c_void_p),
    "FPDF_RenderPageBitmap": (None, c_void_p, c_void_p, *[c_int] * 6),
    "FPDFPage_GetRotation": (c_int, c_void_p),
    "FPDFPage_SetRotation": (None, c_void_p, c_int),
    "FPDFPage_SetRotation": (None, c_void_p, c_int),
    "FPDFPage_GetAnnotCount": (c_int, c_void_p),
    "FPDFPage_CountObjects": (c_int, c_void_p),
    "FPDFPage_GetObject": (c_void_p, c_void_p, c_int),
    "FPDFFormObj_CountObjects": (c_int, c_void_p),
    "FPDFFormObj_GetObject": (c_void_p, c_void_p, c_ulong),
    "FPDFPageObj_GetType": (c_int, c_void_p),
    "FPDFPageObj_GetBounds": (c_int, c_void_p, *[POINTER(c_float)] * 4),
    "FPDFPageObj_GetMatrix": (c_int, c_void_p, POINTER(Matrix)),
    "FPDFPageObj_HasTransparency": (c_int, c_void_p),
    "FPDFPageObj_GetClipPath": (c_void_p, c_void_p),
    "FPDFClipPath_CountPaths": (c_int, c_void_p),
    "FPDFClipPath_CountPathSegments": (c_int, c_void_p, c_int),
    "FPDFClipPath_GetPathSegment": (c_void_p, c_void_p, c_int, c_int),
    "FPDFPathSegment_GetPoint": (c_int, c_void_p, POINTER(c_float), POINTER(c_float)),
    "FPDFTextObj_GetTextRenderMode": (c_int, c_void_p),
    "FPDFImageObj_GetImageMetadata": (c_int, c_void_p, c_void_p, POINTER(ImageFacts)),
    "FPDFImageObj_GetImageFilterCount": (c_int, c_void_p),
    "FPDFImageObj_GetImageFilter": (c_ulong, c_void_p, c_int, c_char_p, c_ulong),
    "FPDFImageObj_GetImageDataRaw": (c_ulong, c_void_p, c_char_p, c_ulong),
    "FPDFText_LoadPage": (c_void_p, c_void_p),
    "FPDFText_ClosePage": (None, c_void_p),
    "FPDFText_CountChars": (c_int, c_void_p),
    "FPDFText_GetUnicode": (c_uint, c_void_p, c_int),
    "FPDFText_GetCharAngle": (c_float, c_void_p, c_int),
    "FPDFText_GetCharAngle": (c_float, c_void_p, c_int),
    "FPDFText_GetCharBox": (c_int, c_void_p, c_int, *[POINTER(c_double)] * 4),
    "FPDFText_GetLooseCharBox": (c_int, c_void_p, c_int, POINTER(Rect)),
    "FPDFText_GetCharOrigin": (c_int, c_void_p, c_int, *[POINTER(c_double)] * 2),
}


class Pdfium:
    """PDFium's functions, without the `FPDF` and `_` of their names: `FPDFText_LoadPage` is
    `text_LoadPage`, and `FPDF_LoadPage` is `LoadPage`."""

    def __init__(self):
        library = ctypes.CDLL(find_library())
        for name, (result, *arguments) in FUNCTIONS.items():
            function = getattr(library, name)
            function.restype, function.argtypes = result, arguments
            group, _, rest = name.removeprefix("FPDF").partition("_")
            setattr(self, f"{group.lower()}_{rest}" if group else rest, function)
        self.InitLibrary()

    def open(self, file, password=None):
        password = None if password is None else password.encode()
        document = self.LoadDocument(os.fsencode(file), password)
        if not document or self.GetPageCount(document) < 1:
            code = self.GetLastError()
            raise PdfiumError(ERRORS.get(code, "PDFium can't read it"))
        return document

    def objects(self, page, depth=4):
        """The kind and handle of each object on a page, also inside forms."""
        stack = [(page, self.page_CountObjects, self.page_GetObject, 0)]
        while stack:
            parent, count, get, level = stack.pop()
            for i in range(count(parent)):
                item = get(parent, i)
                kind = self.pageobj_GetType(item)
                yield kind, item
                if kind == FORM and level < depth - 1:
                    stack.append(
                        (item, self.formobj_CountObjects, self.formobj_GetObject, level + 1)
                    )


def find_library():
    name = "pdfium.dll" if os.name == "nt" else "libpdfium.so"
    for folder in sys.path:
        path = os.path.join(folder, "pypdfium2_raw", name)
        if os.path.exists(path):
            return path
    raise ImportError("no pypdfium2")
