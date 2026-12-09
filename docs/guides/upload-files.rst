Upload Files
============

Upload RHEED videos, images, or XPS files for analysis. Use this when you have
existing files on disk. For live instrument data, see :doc:`stream-rheed` or
:doc:`stream-timeseries`.

Supported Formats
-----------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Type
     - Extensions
   * - RHEED video
     - ``.mp4``, ``.avi``, ``.mov``, ``.webm``, ``.h5``, ``.imm``
   * - RHEED image
     - ``.png``, ``.jpg``, ``.jpeg``, ``.gif``, ``.bmp``, ``.img``, ``.pdf``
   * - XPS
     - ``.vms``, ``.spe``, ``.spc``, ``.dat``, ``.txt``
   * - SEM
     - ``.tif``, ``.tiff``, ``.png``, ``.jpg``, ``.jpeg``, ``.bmp``
   * - Ellipsometry
     - ``.txt``, ``.csv``, ``.dat``
   * - Optical microscopy
     - ``.png``, ``.jpg``, ``.jpeg``, ``.tiff``, ``.tif``, ``.gif``, ``.bmp``, ``.img``, ``.pdf``
   * - Raman
     - ``.txt``, ``.csv``
   * - Photoluminescence
     - ``.txt``, ``.csv``
   * - SIMS
     - ``.xlsx``, ``.xls``
   * - OES
     - ``.txt``, ``.csv``
   * - Tool state/logs
     - ``.csv``, ``.txt``, ``.log``, ``.dat``, ``.xml``
   * - Archives
     - ``.zip``, ``.tar``, ``.gz``, ``.lzma``, ``.7z``, ``.rar``

Basic Upload
------------

.. code-block:: python

   from atomscale import Client

   client = Client()

   client.upload(files=[
       "/data/growths/2025-02-10/sample_001.mp4",
       "/data/growths/2025-02-10/sample_002.mp4",
   ])

You can mix different file types in a single upload call.

Upload with Sample Name
-----------------------

Link uploads to a sample for easier organization:

.. code-block:: python

   client.upload(
       files=["growth.mp4"],
       physical_sample="GaN-2025-001",
   )

Declare the Data Type
---------------------

By default Atomscale works out each file's type from its extension and content.
Some extensions fit several types (a ``.png`` can be an optical micrograph, an
SEM image, or a RHEED frame), so state the type when you know it:

.. code-block:: python

   client.upload(
       files=["wafer_top.png", "wafer_edge.jpg"],
       data_type="optical",
   )

Every file in the call, including each file inside an archive, takes the type
you give. To upload files of different types, make one call per type.

Accepted values: ``rheed``, ``optical``, ``tool_state``, ``xps``, ``xrd``,
``xrr``, ``sem``, ``afm``, ``raman``, ``photoluminescence``, ``ellipsometry``,
``oes``, ``sims``, ``arpes``, ``uv_vis``, ``recipe``, and ``unknown`` (store the
file without analysing it). ``metrology`` and ``pl`` are accepted as aliases of
``tool_state`` and ``photoluminescence``. ``rheed`` covers both images and
videos; Atomscale tells them apart by extension. Any other value raises
``ClientError`` before anything is uploaded.

.. note::

   A declared type replaces Atomscale's own classification. Atomscale does not
   check the file's extension against it, so declare a type only for files in
   a format that type supports (see the table above).

Disable Progress Bars
---------------------

For scripts or CI environments:

.. code-block:: python

   client = Client(mute_bars=True)
   client.upload(files=["growth.mp4"])

What Happens Next
-----------------

1. Files upload to Atomscale (large files stream in chunks automatically)
2. Analysis pipelines start processing
3. Results appear in the web app and are searchable via the API

.. note::

   Processing runs asynchronously. Use :doc:`search-and-download` to check
   when analysis completes (``status="success"``).
