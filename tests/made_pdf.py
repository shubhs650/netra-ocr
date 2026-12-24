# SPDX-License-Identifier: Apache-2.0
"""Writes the small PDFs that the page source's tests need."""


class MadePdf:
    def __init__(self, pages):
        """Starts a PDF. Object 1 is its catalog and 2 the list of its pages, whose objects have the
        numbers in `pages`."""
        self.out, self.places = bytearray(b"%PDF-1.7\n"), []
        kids = b" ".join(b"%d 0 R" % page for page in pages)
        self.add(b"<</Type/Catalog/Pages 2 0 R>>")
        self.add(b"<</Type/Pages/Count %d/Kids[%b]>>" % (len(pages), kids))

    def add(self, body):
        """Adds the object with the next number."""
        self.places.append(len(self.out))
        self.out.extend(b"%d 0 obj\n%b\nendobj\n" % (len(self.places), body))

    def stream(self, dictionary, data):
        self.add(b"<<%b/Length %d>>stream\n%b\nendstream" % (dictionary, len(data), data))

    def finish(self):
        start, size = len(self.out), len(self.places) + 1
        table = b"".join(b"%010d 00000 n \n" % place for place in self.places)
        self.out += b"xref\n0 %d\n0000000000 65535 f \n%b" % (size, table)
        self.out += b"trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (size, start)
        return bytes(self.out)
