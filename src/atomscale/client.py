"""Main client for interacting with the Atomscale API."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal, get_args

import pandas as pd
from numpy.typing import NDArray
from pandas import DataFrame
from requests.exceptions import RequestException

from atomscale.core import BaseClient, ClientError, _FileSlice, _part_sha256
from atomscale.core.utils import _make_progress, normalize_path
from atomscale.results import (
    ChangepointResult,
    EllipsometryResult,
    EmbeddingsResult,
    OpticalResult,
    PhotoluminescenceResult,
    RamanResult,
    RecipeResult,
    RHEEDImageResult,
    RHEEDVideoResult,
    SimilarityTrajectoryResult,
    ToolStateResult,
    UnknownResult,
    XPSResult,
    XRDResult,
    _get_rheed_image_result,
    decode_mask_rle,
)
from atomscale.results.group import PhysicalSampleResult, ProjectResult
from atomscale.rheed_metadata import rheed_azimuths_to_dataframe
from atomscale.samples import (
    ai_summaries_to_dataframe,
    ai_summary_row,
    process_steps_to_dataframe,
    spatial_annotations_to_dataframe,
)
from atomscale.timeseries.align import align_timeseries
from atomscale.timeseries.physical_sample import (
    physical_sample_timeseries_to_dataframe,
)
from atomscale.timeseries.registry import get_provider
from atomscale.tools import ToolType, as_tool

TimeseriesDomain = Literal["rheed", "optical", "tool_state"]

_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})

# Fixed metric identifier the matches endpoint requires. Kept internal so callers
# don't have to choose one; this value is available for effectively all RHEED data.
_DEFAULT_SIMILARITY_METRIC = "specular_intensity"

# The frame-mask endpoint serves at most this many frames (an inclusive window) per
# request, so longer spans are fetched as consecutive windows.
_FRAME_MASK_WINDOW = 500


def _retry_client_call(
    fn: Callable[..., Any],
    *args: Any,
    attempts: int = 4,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    **kwargs: Any,
) -> Any:
    """Retry a `_post_or_put`/`_get` style call on transient errors.

    Retries on `ClientError` whose `status_code` is in `_RETRYABLE_STATUSES`
    and on transport-level `RequestException`s (connection drops,
    chunked-encoding errors, etc.). Uses exponential backoff capped at
    `max_delay`. Re-raises the last exception when `attempts` is exhausted.
    """
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except ClientError as exc:
            if exc.status_code not in _RETRYABLE_STATUSES or i == attempts - 1:
                raise
        except RequestException:
            if i == attempts - 1:
                raise
        time.sleep(min(base_delay * (2**i), max_delay))
    # Defensive: loop above always returns or raises, but appease type checkers.
    raise RuntimeError("unreachable")  # pragma: no cover


# The RHEED catalogue types a backend older than the unified-types release
# understands. Callers may still pass either name; both mean "rheed", and
# whether the stage turned is read from the stored per-view rpm instead.
_LEGACY_RHEED_TYPES = ("rheed_stationary", "rheed_rotating")

# The data types an upload can declare: AtomCloud's ``DataStream`` values, plus the
# SDK's own aliases. ``rheed`` covers images and videos alike; AtomCloud tells them
# apart by file extension. ``unknown`` stores the file without analysing it.
UploadDataType = Literal[
    "rheed",
    "optical",
    "tool_state",
    "metrology",
    "xps",
    "xrd",
    "xrr",
    "sem",
    "afm",
    "raman",
    "photoluminescence",
    "pl",
    "ellipsometry",
    "oes",
    "sims",
    "arpes",
    "uv_vis",
    "recipe",
    "unknown",
]

_UPLOAD_DATA_TYPE_ALIASES = {"metrology": "tool_state", "pl": "photoluminescence"}
_UPLOAD_DATA_TYPES = frozenset(get_args(UploadDataType))


def _upload_data_stream(data_type: str) -> str:
    """The ``data_stream`` AtomCloud expects for an upload declared as ``data_type``."""
    if data_type not in _UPLOAD_DATA_TYPES:
        hint = (
            " Use 'rheed'; AtomCloud tells RHEED images and videos apart by extension."
            if data_type == "rheed_image" or data_type in _LEGACY_RHEED_TYPES
            else ""
        )
        raise ClientError(
            f"Unknown upload data_type {data_type!r}. Expected one of: "
            f"{', '.join(sorted(_UPLOAD_DATA_TYPES))}.{hint}"
        )
    return _UPLOAD_DATA_TYPE_ALIASES.get(data_type, data_type)


# Files above one part upload in parts of this size, each with its SHA-256.
_UPLOAD_PART_SIZE = 40 * 1024 * 1024  # 40 MiB


class Client(BaseClient):
    """Atomic Data Sciences API client"""

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str | None = None,
        mute_bars: bool = False,
    ):
        """
        Args:
            api_key (str | None): API key. Explicit value takes precedence; if None, falls back to AS_API_KEY environment variable.
            endpoint (str): Root API endpoint. Explicit value takes precedence; if None, falls back to AS_API_ENDPOINT environment variable,
                defaulting to 'https://api.atomscale.ai/' if not set.
            mute_bars (bool): Whether to mute progress bars. Defaults to False.
        """

        if api_key is None:
            api_key = os.environ.get("AS_API_KEY", os.environ.get("ATOMSCALE_API_KEY"))

        if endpoint is None:
            endpoint = os.environ.get("AS_API_ENDPOINT") or "https://api.atomscale.ai/"

        if api_key is None:
            raise ValueError("No valid Atomscale API key supplied")

        self.mute_bars = mute_bars

        super().__init__(api_key=api_key, endpoint=endpoint)

    def _search_entries(self, params: dict[str, Any]) -> Any:
        """``data_entries/`` with a fallback for a pre-unification backend.

        The catalogue type enum used to hold ``rheed_stationary`` and
        ``rheed_rotating`` where it now holds a single ``rheed``. Requests carry
        the canonical name; a backend still on the old enum rejects it as an
        enum violation (422), so the two names it does understand are queried
        and their rows concatenated. Only that backend pays the extra requests,
        and callers get the same rows from either one.
        """
        try:
            return self._get(sub_url="data_entries/", params=params)
        except ClientError as error:
            if params.get("data_type") != "rheed" or error.status_code != 422:
                raise

        rows: list[Any] = []
        for legacy_type in _LEGACY_RHEED_TYPES:
            rows.extend(
                self._get(
                    sub_url="data_entries/", params={**params, "data_type": legacy_type}
                )
                or []
            )
        return rows

    def search(
        self,
        keywords: str | list[str] | None = None,
        include_organization_data: bool = True,
        data_ids: str | list[str] | None = None,
        physical_sample_ids: str | list[str] | None = None,
        project_ids: str | list[str] | None = None,
        data_type: Literal[
            "rheed_image",
            "rheed",
            # Accepted for backward compatibility: a backend that predates the
            # unified RHEED type still catalogues entries under these names, and
            # callers written against it keep working. Both resolve to "rheed";
            # rotation is read from the stored per-view rpm, not the name.
            "rheed_stationary",
            "rheed_rotating",
            "xps",
            "xrd",
            "photoluminescence",
            "pl",
            "raman",
            "recipe",
            "optical",
            "metrology",
            "tool_state",
            "ellipsometry",
            "all",
        ] = "all",
        status: Literal[
            "success",
            "pending",
            "error",
            "running",
            "stream_active",
            "stream_interrupted",
            "stream_finalizing",
            "stream_error",
            "all",
        ] = "all",
        growth_length: tuple[int | None, int | None] = (None, None),
        upload_datetime: tuple[datetime | None, datetime | None] = (None, None),
        last_updated: tuple[datetime | None, datetime | None] = (None, None),
        last_accessed_datetime: tuple[datetime | None, datetime | None] | None = None,
    ) -> DataFrame:
        """Search and obtain data catalogue entries

        Args:
            keywords (str | list[str] | None): Keyword or list of keywords to search all data catalogue fields with.
                This searching is applied after all other explicit filters. Defaults to None.
            include_organization_data (bool): Whether to include catalogue entries from other users in
                your organization. Defaults to True.
            data_ids (str | list[str] | None): Data ID or list of data IDs. Defaults to None.
            physical_sample_ids (str | list[str] | None): Physical sample ID or list of IDs. Defaults to None.
            project_ids (str | list[str] | None): Project ID or list of IDs. Defaults to None.
            data_type: Type of data. ``"tool_state"`` is canonical;
                ``"metrology"`` remains accepted as a deprecated compatibility alias.
            status (Literal["success", "pending", "error", "running", "all"]): Analyzed status of the data. Defaults to "all".
            growth_length (tuple[int | None, int | None]): Minimum and maximum values of the growth length in seconds.
                Defaults to (None, None) which will include all non-video data.
            upload_datetime (tuple[datetime | None, datetime | None]): Minimum and maximum values of the upload datetime.
                Defaults to (None, None).
            last_updated (tuple[datetime | None, datetime | None]): Minimum and maximum values of the last
                updated datetime. Defaults to (None, None).
            last_accessed_datetime: Deprecated alias for ``last_updated``; will be removed in a future release.

        Returns:
            (DataFrame): Pandas DataFrame containing matched entries in the data catalogue.
                If no entries match, the frame has zero rows and retains the standard columns.

        """
        if last_accessed_datetime is not None:
            warnings.warn(
                "Client.search(last_accessed_datetime=...) is deprecated; "
                "use last_updated=... instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            last_updated = last_accessed_datetime

        params = {
            "keywords": keywords,
            "include_organization_data": include_organization_data,
            "data_ids": data_ids,
            "physical_sample_ids": physical_sample_ids,
            "project_ids": project_ids,
            # Map the legacy "metrology" filter to its renamed "tool_state"
            # char-source so it resolves against the current backend, which
            # validates this param as an enum that no longer accepts "metrology".
            # "rheed_stationary" / "rheed_rotating" were unified into "rheed",
            # so requests carry the canonical name and a backend that predates
            # the change is handled by the fallback in ``_search_entries``.
            "data_type": (
                None
                if data_type == "all"
                else "tool_state"
                if data_type == "metrology"
                else "photoluminescence"
                if data_type == "pl"
                else "rheed"
                if data_type in _LEGACY_RHEED_TYPES
                else data_type
            ),
            "status": status,
            "growth_length_min": growth_length[0],
            "growth_length_max": growth_length[1],
            "upload_datetime_min": upload_datetime[0],
            "upload_datetime_max": upload_datetime[1],
            "last_updated_min": last_updated[0],
            "last_updated_max": last_updated[1],
        }

        data = self._search_entries(params)
        column_mapping = {
            "data_id": "Data ID",
            "upload_datetime": "Upload Datetime",
            "last_updated": "Last Updated",
            "char_source_type": "Type",
            "raw_name": "File Name",
            "pipeline_status": "Status",
            "raw_file_type": "File Type",
            "tool_name": "Instrument Source",
            # The name an AtomCloud from before instruments were renamed tools sends.
            "source_name": "Instrument Source",
            "sample_name": "Sample Name",
            "growth_length": "Growth Length",
            "physical_sample_id": "Physical Sample ID",
            "physical_sample_name": "Physical Sample Name",
            "physical_sample_source": "Physical Sample Source",
            "sample_match": "Sample Match",
            "detail_note_content": "Sample Notes",
            "detail_note_last_updated": "Sample Notes Last Updated",
            "file_metadata": "File Metadata",
            "tags": "Tags",
            "name": "Owner",
            "workspaces": "Workspaces",
            "project_ids": "Project ID",
            "project_names": "Project Name",
            "sha3_256": "sha256",
            "collected_datetime": "Collected Datetime",
            "has_instrument_logs": "Has Instrument Logs",
        }

        columns_to_drop = [
            "user_id",
            "tool_id",
            "synth_source_id",
            "target_material_id",
            "processed_file_type",
            "bucket_file_name",
            "projects",
        ]
        catalogue = DataFrame(data)

        if "projects" in catalogue.columns:
            catalogue["project_ids"] = catalogue["projects"].apply(
                lambda projects: projects[0].get("id") if projects else None
            )
            catalogue["project_names"] = catalogue["projects"].apply(
                lambda projects: projects[0].get("name") if projects else None
            )

        if len(catalogue):
            if "detail_note_last_updated" in catalogue.columns:
                catalogue["detail_note_last_updated"] = catalogue[
                    "detail_note_last_updated"
                ].apply(lambda v: None if (pd.isna(v) or v == "NaT") else v)
            drop_cols = [col for col in columns_to_drop if col in catalogue.columns]
            catalogue = catalogue.drop(columns=drop_cols)

        catalogue = catalogue.rename(columns=column_mapping)

        desired_order = [
            "Data ID",
            "File Name",
            "Type",
            "Status",
            "File Type",
            "Instrument Source",
            "Sample Name",
            "Physical Sample ID",
            "Physical Sample Name",
            "Physical Sample Source",
            "Sample Match",
            "Project ID",
            "Project Name",
            "Growth Length",
            "Upload Datetime",
            "Last Updated",
            "Sample Notes",
            "Sample Notes Last Updated",
            "File Metadata",
            "Tags",
            "Owner",
            "Workspaces",
            "sha256",
            "Collected Datetime",
            "Has Instrument Logs",
        ]
        if catalogue.empty:
            return DataFrame(columns=desired_order)

        ordered_cols = [col for col in desired_order if col in catalogue.columns] + [
            col for col in catalogue.columns if col not in desired_order
        ]

        return catalogue[ordered_cols]

    def get(
        self, data_ids: str | list[str]
    ) -> list[
        RHEEDVideoResult
        | RHEEDImageResult
        | XPSResult
        | XRDResult
        | PhotoluminescenceResult
        | RamanResult
        | OpticalResult
        | ToolStateResult
        | RecipeResult
        | EllipsometryResult
        | UnknownResult
    ]:
        """Get analyzed data results

        Args:
            data_ids (str | list[str]): Data ID or list of data IDs from the data catalogue to obtain analyzed results for.

        Returns:
            list[atomscale.results.RHEEDVideoResult | atomscale.results.RHEEDImageResult | atomscale.results.XPSResult | atomscale.results.XRDResult]:
                List of result objects

        """
        if isinstance(data_ids, str):
            data_ids = [data_ids]

        # Chunk requests to avoid overly long query strings
        data: list[dict] = []
        chunk_size = 100
        chunks = [
            data_ids[i : i + chunk_size]  # type: ignore[index]
            for i in range(0, len(data_ids), chunk_size)
        ]

        for chunk in chunks:
            chunk_data: list[dict] | dict | None = self._get(  # type: ignore[assignment]
                sub_url="data_entries/",
                params={
                    "data_ids": chunk,
                    "include_organization_data": True,
                },
            )
            if chunk_data:
                data.extend(
                    chunk_data if isinstance(chunk_data, list) else [chunk_data]
                )

        kwargs_list = []
        for entry in data:
            data_id = entry["data_id"]
            data_type = entry["char_source_type"]
            kwargs_list.append(
                {
                    "data_id": data_id,
                    "data_type": data_type,
                    "catalogue_entry": entry,
                }
            )

        # sort by submission order; this is important to match external labels
        kwargs_list = sorted(kwargs_list, key=lambda x: data_ids.index(x["data_id"]))

        with _make_progress(self.mute_bars, False) as progress:
            return self._multi_thread(
                self._get_result_data,
                kwargs_list,
                progress,
                progress_description="Obtaining data results",
            )

    def get_changepoints(
        self,
        data_ids: str | list[str],
        latest_only: bool = True,
        detection_method: (
            Literal["forecasting", "clustering", "intensity_profile"] | None
        ) = "intensity_profile",
        severity: Literal["info", "warning", "critical"] | None = "critical",
        as_dataframe: bool = True,
    ) -> DataFrame | list[ChangepointResult]:
        """Get changepoint detection records for one or more data IDs.

        Args:
            data_ids (str | list[str]): Data ID or list of data IDs from the data catalogue.
            latest_only (bool): If True (default), only return changepoints from the most
                recently completed detection run for each (data_id, detection_method) pair.
                If False, return all changepoints from every historical run.
            detection_method (str | None): Filter to a single detection method. One of
                "forecasting", "clustering", "intensity_profile". Defaults to "intensity_profile".
                Pass None to include all detection methods.
            severity (str | None): Filter to a single severity level. One of "info",
                "warning", "critical". Defaults to "critical". Pass None to include all
                severities.
            as_dataframe (bool): If True (default) return a pandas DataFrame. If False
                return a list of ChangepointResult objects.

        Returns:
            DataFrame | list[ChangepointResult]: Changepoint records matching the filters.
        """
        if isinstance(data_ids, str):
            data_ids = [data_ids]

        records: list[dict] = []
        chunk_size = 100
        chunks = [
            data_ids[i : i + chunk_size] for i in range(0, len(data_ids), chunk_size)
        ]

        for chunk in chunks:
            payload: dict | None = self._get(  # type: ignore[assignment]
                sub_url="changepoints/",
                params={"data_ids": chunk, "latest_only": latest_only},
            )
            if payload:
                records.extend(payload.get("changepoints", []))

        if detection_method is not None:
            records = [
                r for r in records if r.get("detection_method") == detection_method
            ]
        if severity is not None:
            records = [r for r in records if r.get("severity") == severity]

        if as_dataframe:
            # Keep only the label itself; drop label provenance/metadata fields.
            _drop = {
                "label_category",
                "label_notes",
                "label_source",
                "label_confidence",
                "labeled_at",
                "labeled_by_user_id",
                "similar_neighbor_ids",
            }
            rows = [
                {
                    **{k: v for k, v in r.items() if k not in _drop},
                    "label": r.get("label_category"),
                }
                for r in records
            ]
            return DataFrame(rows)
        return [ChangepointResult.from_api(r) for r in records]

    def get_similarity_trajectory(
        self,
        source_id: str,
        *,
        workflow: str = "rheed",
        last_n: int | None = None,
        window_span: float | None = None,
        reference_ids: list[str] | None = None,
        softmax_mode: str | None = None,
        reference_n_values: int | None = None,
    ) -> SimilarityTrajectoryResult:
        """Fetch a one-shot similarity trajectory for a source data_id or physical_sample_id.

        Args:
            source_id: Data ID or physical sample ID the trajectory is computed against.
            workflow: Similarity workflow name (e.g. "rheed"). Defaults to
                "rheed".
            last_n: If set, only fetch the last N points of the trajectory.
            window_span: Optional window span parameter forwarded to the provider.
            reference_ids: Optional list of reference data IDs to compare against.
            softmax_mode: Optional softmax mode forwarded to the provider.
            reference_n_values: Optional number of reference values forwarded to the provider.

        Returns:
            SimilarityTrajectoryResult with the populated timeseries DataFrame.
        """
        provider = get_provider("similarity_trajectory")
        kwargs: dict[str, Any] = {"workflow": workflow}
        if last_n is not None:
            kwargs["last_n"] = last_n
        if window_span is not None:
            kwargs["window_span"] = window_span
        if reference_ids is not None:
            kwargs["reference_ids"] = reference_ids
        if softmax_mode is not None:
            kwargs["softmax_mode"] = softmax_mode
        if reference_n_values is not None:
            kwargs["reference_n_values"] = reference_n_values

        raw = provider.fetch_raw(self, source_id, **kwargs)
        ts_df = provider.to_dataframe(raw)
        return provider.build_result(
            self,
            source_id,
            "similarity_trajectory",
            ts_df,
            workflow=workflow,
            window_span=window_span or 0.0,
        )

    def query_rheed_embeddings(
        self,
        data_id: str,
        *,
        workflow: str = "rheed",
        window_span: float = 60.0,
        kind: Literal["prototype", "window"] = "prototype",
        top_k: int = 10,
    ) -> DataFrame:
        """Find RHEED data items whose embeddings are most similar to this one.

        Runs k-NN over the embedding index using this item's own vectors and
        returns the best-matching *other* data items ("find similar growths").

        Args:
            data_id: Data ID whose vectors seed the query.
            workflow: Similarity workflow name. Defaults to "rheed".
            window_span: Embedding window span in seconds (must match an embedded span).
            kind: "prototype" (coarse, default) or "window" (finer, more queries).
            top_k: Max neighbors to return. The backend caps this at 30.

        Returns:
            DataFrame with columns ``data_id``, ``similarity`` (1 = identical), and
            locus columns (``source_index``, ``neighbor_index``, ``real_time_seconds``,
            ``unix_time_ms``), sorted by descending similarity. Empty when this item
            has no embeddings for the given (workflow, window_span).
        """
        from atomscale.similarity.embedding_provider import RHEEDEmbeddingProvider

        provider = RHEEDEmbeddingProvider()
        params: dict[str, Any] = {
            "workflow": workflow,
            "window_span": window_span,
            "kind": kind,
            "top_k": top_k,
        }
        raw = provider.fetch_neighbors_raw(self, data_id, **params)
        return provider.neighbors_to_dataframe(raw)

    def get_embeddings(
        self,
        data_id: str,
        *,
        workflow: str = "rheed",
        window_span: float = 60.0,
        kind: Literal["window", "prototype"] = "window",
        offset: int = 0,
        limit: int | None = None,
        vector: Literal["z", "u_last"] | None = None,
    ) -> EmbeddingsResult:
        """Fetch embedding vectors for a data entry.

        With ``workflow="ellipsometry"`` this returns the SE film vectors of an
        ellipsometry recording: one vector per window end, in time order, from the
        encoder version currently served (``result.encoder_identity``). Its windows
        are counted in samples, so ``window_span`` is not sent and
        ``result.window_span`` is ``None``; ``result.real_times``,
        ``result.sample_indices`` and ``result.window_widths`` locate each window.
        ``kind="prototype"`` is not available for ellipsometry.

        Args:
            data_id: Data ID to fetch embeddings for.
            workflow: Similarity workflow name (e.g. ``"rheed"``, ``"optical"``,
                ``"ellipsometry"``). Defaults to ``"rheed"``.
            window_span: Window span in seconds. Defaults to ``60.0``. Ignored for
                ellipsometry.
            kind: ``"window"`` for one time-resolved vector per window (with
                ``real_times`` / ``unix_times_ms``), or ``"prototype"`` for a small
                set of representative vectors (with ``cluster_sizes``). Defaults to
                ``"window"``.
            offset: Number of leading vectors to skip. Defaults to ``0``.
            limit: Maximum number of vectors to return. ``None`` (default) returns
                every window in one call, up to the server's window cap (see
                ``result.capped``), so paging is only needed to bound the
                response size.
            vector: Ellipsometry only: ``"z"`` (the window embedding, the server's
                default) or ``"u_last"`` (the window's last patch feature).

        Returns:
            EmbeddingsResult: The embedding vectors and associated metadata. When
            no embeddings are available for this data (workflow / window span), a
            :class:`UserWarning` is emitted and an empty result is returned, so
            loops over many IDs don't crash. ``result.count`` is the total number
            of vectors available before ``offset`` / ``limit``; the number actually
            returned is ``len(result.vectors)``. To page, keep fetching with
            ``offset`` advanced by ``len(result.vectors)`` while
            ``result.truncated`` is True. ``result.capped`` means the server hit
            its window cap, so the recording may have windows past
            ``result.count`` that no page returns.

        Raises:
            ValueError: ``kind="prototype"`` with ellipsometry, or ``vector`` with
                any other workflow.
        """
        params: dict[str, Any] = {"kind": kind, "offset": offset, "limit": limit}
        if workflow == "ellipsometry":
            if kind == "prototype":
                raise ValueError(
                    "Ellipsometry embeddings have no prototypes; use kind='window'."
                )
            if vector is not None:
                params["vector"] = vector
            span: float | None = None
        else:
            if vector is not None:
                raise ValueError("`vector` applies only to workflow='ellipsometry'.")
            params["window_span"] = window_span
            span = window_span

        payload: dict | None = self._get_by_workflow(  # type: ignore[assignment]
            "similarity/{workflow}/" + f"{data_id}/embeddings/",
            workflow,
            params=params,
        )
        return EmbeddingsResult.from_api(
            payload,
            data_id=data_id,
            workflow=workflow,
            kind=kind,
            window_span=span,
        )

    def get_similarity_matches(
        self,
        source_id: str,
        *,
        workflow: str = "rheed",
        window_span: float = 60.0,
        live_comparison: bool = False,
        limit: int | None = None,
    ) -> DataFrame:
        """Fetch the top similarity matches for a source data entry.

        Args:
            source_id: Data ID (or physical sample ID) to find matches for.
            workflow: Similarity workflow name. Defaults to ``"rheed"``.
            window_span: Window span in seconds. Defaults to ``60.0``.
            live_comparison: When ``True``, also include the source entry's most
                recent (still-streaming) data in the comparison. Defaults to ``False``.
            limit: Maximum number of matches to return. ``None`` (default) uses the
                server default.

        Returns:
            DataFrame: Columns ``["data_id", "item_name", "similarity"]``, one row
            per match. Empty (with those columns) when there are no matches or the
            source is not found.
        """
        payload = self._get_by_workflow(
            "similarity/{workflow}/" + f"{source_id}/matches/",
            workflow,
            params={
                "metric": _DEFAULT_SIMILARITY_METRIC,
                "windowSpan": window_span,
                "usePrototypes": True,
                "liveComparison": live_comparison,
                "limit": limit,
            },
        )

        columns = ["data_id", "item_name", "similarity"]
        if not payload:
            rows: list[dict] = []
        elif isinstance(payload, dict):
            # Tolerate a wrapped ``{"matches": [...]}`` shape.
            rows = payload.get("matches", []) or []
        else:
            rows = payload

        # Responses may use camelCase keys; normalize to the snake_case column
        # names (snake_case keys pass through unchanged).
        matches = DataFrame(rows).rename(
            columns={"dataId": "data_id", "itemName": "item_name"}
        )

        # Always return exactly these columns: any missing one is filled with NA
        # and any extra fields are dropped, so empty and populated results match.
        return matches.reindex(columns=columns)

    def get_rheed_timeseries(
        self,
        data_id: str,
        *,
        property_names: list[str] | None = None,
        include_low_level_features: bool = False,
        include_masks: bool = False,
        last_n: int | None = None,
        elapsed_seconds: float | None = None,
    ) -> DataFrame:
        """Fetch the RHEED feature timeseries for a data entry.

        Unlike :meth:`get`, which returns only the standard feature set, this
        method can also return the full set of low-level features and filter which
        points are returned.

        Args:
            data_id: Data ID of the RHEED video.
            property_names: Restrict the result to these feature names. These are
                the underlying property names (e.g. ``specular_intensity``,
                ``referenced_strain``), which may differ from the display column
                names in the returned DataFrame. ``None`` (default) returns the
                standard set.
            include_low_level_features: When ``True``, include the full set of
                low-level per-point features as additional columns. Defaults to
                ``False``.
            include_masks: When ``True``, fetch the per-frame RHEED segmentation
                masks (see :meth:`get_frame_masks`) and attach them to the
                DataFrame as ``mask_rle`` / ``mask_height`` / ``mask_width``
                columns, joined on the ``Frame Number`` axis. Only masks for the
                frames the returned series spans are fetched, so this respects any
                ``last_n`` / ``elapsed_seconds`` window rather than pulling the whole
                video's masks. Coverage is sparse (featurized frames only), so rows
                whose frame has no mask — and all rows when the video has no mask
                artifact — get NA in those columns. Decode a row's ``mask_rle`` with
                :func:`atomscale.results.decode_mask_rle`. Defaults to ``False``.
            last_n: If set, only return the last ``N`` points.
            elapsed_seconds: If set, only return points within the last
                ``elapsed_seconds`` of the recording.

        Returns:
            DataFrame: The RHEED timeseries, indexed by ``["Angle", "Frame Number"]``
            when available. Low-level feature columns are included when
            ``include_low_level_features=True``; mask columns when
            ``include_masks=True``.
        """
        provider = get_provider("rheed")
        raw = provider.fetch_raw(
            self,
            data_id,
            include_low_level_features=include_low_level_features,
            property_names=property_names,
            last_n=last_n,
            elapsed_seconds=elapsed_seconds,
        )
        ts_df = provider.to_dataframe(raw)
        if include_masks:
            # Scope the mask fetch to the frame-number range the returned series
            # actually spans, so a windowed query (``last_n`` / ``elapsed_seconds``)
            # doesn't pull the whole video's masks only to discard most in the join.
            # ``None`` bounds mean an empty series or no frame axis to key on, so
            # there is nothing to fetch or attach.
            bounds = provider.frame_number_bounds(ts_df)
            if bounds is not None:
                first_frame, last_frame = bounds
                mask_rows = self.get_frame_masks(
                    data_id,
                    from_frame=first_frame,
                    to_frame=last_frame,
                    decode=False,
                )
                ts_df = provider.attach_frame_masks(ts_df, mask_rows)  # type: ignore[arg-type]
        return ts_df

    def get_rheed_azimuths(self, data_ids: str | list[str]) -> DataFrame:
        """Return effective labels and motion bounds, one row per stable view.

        Supports parked recordings and threads from rotating recordings. Equal
        labels remain separate rows; view_id identifies each time series.
        """
        if isinstance(data_ids, str):
            data_ids = [data_ids]
        payload = []
        for data_id in data_ids:
            payload.extend(self._get(sub_url=f"rheed/{data_id}/azimuths") or [])
        return rheed_azimuths_to_dataframe(payload)

    def set_rheed_azimuth(
        self,
        data_id: str,
        azimuth: str | None,
        view_id: str | None = None,
    ) -> DataFrame:
        """Set the operator's azimuth on a RHEED recording's views.

        The label overrides the automatic azimuth classifier and is kept when the
        recording is reprocessed. Azimuth tags are not read for RHEED; this and
        ``RHEEDStreamer.initialize(azimuth=...)`` are how an azimuth is declared.

        Args:
            data_id: Data ID of the RHEED recording.
            azimuth: The azimuth, e.g. ``"100"``. ``None`` removes the override and
                returns the views to the classifier's label.
            view_id: The view to label. Required when the recording has rotating
                views, which carry different azimuths; when omitted, every parked
                view of the recording is labelled.

        Returns:
            DataFrame: The recording's views after the change, as
            :meth:`get_rheed_azimuths` returns them.

        Raises:
            ValueError: If no view_id is given and the recording has no parked views
                yet, or has rotating views.
        """
        if view_id is not None:
            view_ids = [view_id]
        else:
            views = self.get_rheed_azimuths(data_id)
            if (views["rpm"] != 0).any():
                raise ValueError(
                    f"RHEED recording {data_id} has rotating views; pass the view_id to label"
                )
            view_ids = views["view_id"].astype(str).tolist()
            if not view_ids:
                raise ValueError(
                    f"RHEED recording {data_id} has no views yet; label it once analysis has "
                    "produced them, or declare a stream's azimuth with "
                    "RHEEDStreamer.initialize(azimuth=...)"
                )
        for target in view_ids:
            updated = self._post_or_put(
                "PATCH",
                sub_url=f"rheed/{data_id}/azimuths/{target}",
                body={"enabled": azimuth is not None, "label": azimuth},
            )
            if updated is None:
                raise ValueError(
                    f"RHEED view {target} not found on recording {data_id}"
                )
        return self.get_rheed_azimuths(data_id)

    def get_frame(
        self,
        data_id: str,
        *,
        frame_index: int = 0,
    ) -> RHEEDImageResult | None:
        """Fetch one RHEED frame of a video as a :class:`RHEEDImageResult`.

        Frames are the video's snapshots, the same ones
        :attr:`RHEEDVideoResult.snapshot_image_data` holds: each view's seed frame
        and any saved pattern, in frame order. A view's frame from a newer analysis
        is read from the video and has no ``pattern_graph``; its per-slot
        measurements are in :meth:`get_rheed_timeseries` with
        ``include_low_level_features=True``.

        Args:
            data_id: Data ID of the RHEED video.
            frame_index: Index into the video's snapshots (supports negative
                indexing), counting only frames that have an image, as
                ``snapshot_image_data`` does. Defaults to ``0`` (the first).

        Returns:
            RHEEDImageResult | None: The frame's image result, or ``None`` if the
            video has no snapshots or ``frame_index`` is out of range.
        """
        provider = get_provider("rheed")
        frames_payload: dict | None = self._get(  # type: ignore[assignment]
            sub_url=provider.snapshot_url(data_id)
        )
        requests = provider.snapshot_requests(
            data_id, frames_payload, self.get_rheed_azimuths(data_id)
        )
        # A frame without an image is skipped, as snapshot_image_data skips it, so
        # an index selects the same frame from either. Frames are fetched only
        # until the index is reached, from the end for a negative one.
        remaining = frame_index if frame_index >= 0 else -frame_index - 1
        for request in requests if frame_index >= 0 else reversed(requests):
            frame = provider.fetch_snapshot(self, request)
            if frame is None:
                continue
            if remaining == 0:
                return frame
            remaining -= 1
        return None

    def get_frame_masks(
        self,
        data_id: str,
        *,
        from_frame: int = 0,
        to_frame: int | None = None,
        decode: bool = False,
    ) -> list[dict[str, Any]] | dict[int, NDArray]:
        """Fetch per-frame RHEED segmentation masks for a processed video.

        Each *featurized* frame of a processed RHEED video carries a binary
        segmentation mask of the diffraction pattern, encoded as a COCO
        run-length-encoding (RLE) ``counts`` string (the same format as the
        single-frame :meth:`get_frame` mask). ``frame_number`` is the absolute
        frame index, keyed identically to the processed video frames and the
        RHEED timeseries ``Frame Number`` axis, so a decoded ``masks[frame_number]``
        overlays that frame of the video fetched via :meth:`download`.

        Coverage is **sparse**: masks exist only for featurized frames. For
        stationary videos that is every frame; for rotating / per-azimuth videos
        it is the sampled subset, so the returned frame numbers are not
        necessarily contiguous — frames without a mask are simply absent.

        Args:
            data_id: Data ID of the RHEED **video** (the same id used for the
                video / timeseries).
            from_frame: First absolute frame number to fetch, inclusive. Must be
                ``>= 0``. Defaults to ``0``.
            to_frame: Last absolute frame number to fetch, inclusive. ``None``
                (default) fetches through the video's last analysed frame (every
                featurized frame from ``from_frame`` onward). Spans longer than the
                server's per-request window are fetched window by window.
            decode: When ``True``, decode each RLE mask into an ``(H, W)`` uint8
                (0/1) NumPy array and return a dict keyed by frame number. When
                ``False`` (default), return the raw rows with the RLE string intact.

        Returns:
            list[dict] | dict[int, NDArray]: When ``decode=False``, a list of row
            dicts each with ``data_id``, ``processed_data_id``, ``frame_number``,
            ``mask_rle``, ``mask_height`` and ``mask_width``. When ``decode=True``,
            a dict ``{frame_number: np.ndarray}`` of decoded ``(H, W)`` uint8 masks.
            Returns an empty list / dict when the video has no per-frame mask
            artifact (e.g. a non-RHEED item, or a video processed before per-frame
            masks were persisted).
        """
        if from_frame < 0:
            raise ValueError(f"from_frame must be >= 0, got {from_frame}")
        if to_frame is not None and to_frame < 0:
            raise ValueError(f"to_frame must be >= 0, got {to_frame}")
        if to_frame is not None and to_frame < from_frame:
            raise ValueError(
                f"to_frame ({to_frame}) must be >= from_frame ({from_frame})"
            )

        # Masks exist only for analysed frames, so the last one bounds the video's.
        resolved_to = (
            to_frame if to_frame is not None else self._last_analysed_frame(data_id)
        )
        if resolved_to is None or resolved_to < from_frame:
            return {} if decode else []

        # `_get` returns None for a 404 ("No frame-mask artifact for this video")
        # and for an empty body; both mean "no masks" for that window.
        pages = self._multi_thread(
            self._get,
            [
                {
                    "sub_url": f"rheed/images/{data_id}/frame_masks",
                    "params": {
                        "from": start,
                        "to": min(start + _FRAME_MASK_WINDOW - 1, resolved_to),
                    },
                }
                for start in range(from_frame, resolved_to + 1, _FRAME_MASK_WINDOW)
            ],
        )
        rows = [row for page in pages for row in page or []]
        if not rows:
            return {} if decode else []

        if not decode:
            return rows

        return {
            row["frame_number"]: decode_mask_rle(
                row["mask_rle"], row["mask_height"], row["mask_width"]
            )
            for row in rows
        }

    def _last_analysed_frame(self, data_id: str) -> int | None:
        """The last frame any view of the RHEED video analysed, or ``None`` if none."""
        raw = get_provider("rheed").fetch_raw(self, data_id, last_n=1)
        frames = [
            point["frame_number"]
            for view in (raw or {}).get("series_by_angle", [])
            for point in view.get("series", [])
            if point.get("frame_number") is not None
        ]
        return max(frames, default=None)

    def iter_poll_similarity_trajectory(
        self,
        source_id: str,
        *,
        interval: float = 1.0,
        last_n: int | None = None,
        **kwargs: Any,
    ) -> Iterator[DataFrame]:
        """Synchronously poll similarity trajectory data, yielding DataFrames.

        Thin wrapper around :func:`atomscale.similarity.iter_poll_trajectory`.
        See that function for the full set of keyword arguments
        (`distinct_by`, `until`, `max_polls`, `fire_immediately`, `jitter`,
        `on_error`).
        """
        from atomscale.similarity import polling as _similarity_polling

        return _similarity_polling.iter_poll_trajectory(
            self, source_id, interval=interval, last_n=last_n, **kwargs
        )

    def aiter_poll_similarity_trajectory(
        self,
        source_id: str,
        *,
        interval: float = 1.0,
        last_n: int | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[DataFrame]:
        """Asynchronously poll similarity trajectory data without blocking the loop.

        Thin wrapper around :func:`atomscale.similarity.aiter_poll_trajectory`.
        """
        from atomscale.similarity import polling as _similarity_polling

        return _similarity_polling.aiter_poll_trajectory(
            self, source_id, interval=interval, last_n=last_n, **kwargs
        )

    def start_polling_similarity_trajectory_thread(
        self,
        source_id: str,
        *,
        interval: float = 1.0,
        last_n: int | None = None,
        on_result: Callable[[DataFrame], None],
        **kwargs: Any,
    ) -> threading.Event:
        """Start polling similarity trajectory data in a background daemon thread.

        Returns a :class:`threading.Event` that can be set to stop polling.
        """
        from atomscale.similarity import polling as _similarity_polling

        return _similarity_polling.start_polling_trajectory_thread(
            self,
            source_id,
            interval=interval,
            last_n=last_n,
            on_result=on_result,
            **kwargs,
        )

    def start_polling_similarity_trajectory_task(
        self,
        source_id: str,
        *,
        interval: float = 1.0,
        last_n: int | None = None,
        on_result: Callable[[DataFrame], Any] | None = None,
        **kwargs: Any,
    ) -> asyncio.Task[None]:
        """Start polling similarity trajectory data as an :class:`asyncio.Task`."""
        from atomscale.similarity import polling as _similarity_polling

        return _similarity_polling.start_polling_trajectory_task(
            self,
            source_id,
            interval=interval,
            last_n=last_n,
            on_result=on_result,
            **kwargs,
        )

    def list_physical_samples(self) -> DataFrame:
        """List physical samples available to the user.

        The ``Growth Instrument`` column holds each sample's tool as a dict with the
        keys :meth:`list_growth_instruments` returns, or ``None``. AtomCloud derives
        it from the sample's data items; it cannot be set on the sample. ``Owner``
        is ``None`` once the creator's account is deleted.
        """
        data = self._get(sub_url="physical_samples/")
        if data is None:
            return DataFrame(None)
        samples = DataFrame(data)

        if "projects" in samples.columns:
            samples["project_id"] = samples["projects"].apply(
                lambda projects: projects[0].get("id") if projects else None
            )
            samples["project_name"] = samples["projects"].apply(
                lambda projects: projects[0].get("name") if projects else None
            )

        if "detail_notes" in samples.columns:
            samples["detail_note_content"] = samples["detail_notes"].apply(
                lambda note: note.get("content") if isinstance(note, dict) else None
            )
            samples["detail_note_last_updated"] = samples["detail_notes"].apply(
                lambda note: (
                    note.get("last_updated") if isinstance(note, dict) else None
                )
            )
            samples["detail_note_last_updated"] = samples[
                "detail_note_last_updated"
            ].apply(lambda v: None if (pd.isna(v) or v == "NaT") else v)

        if "growth_instrument" in samples.columns and "tool" not in samples.columns:
            # An AtomCloud from before instruments were renamed tools.
            samples = samples.rename(columns={"growth_instrument": "tool"})
        if "tool" in samples.columns:
            samples["tool"] = samples["tool"].apply(as_tool)

        if "target_material" in samples.columns:
            samples["target_material"] = samples["target_material"].apply(
                lambda tm: (
                    {
                        k: tm.get(k)
                        for k in ("substrate", "sample_name")
                        if isinstance(tm, dict) and k in tm
                    }
                    if isinstance(tm, dict)
                    else tm
                )
            )

        columns_to_drop = [
            "target_material_id",
            "detail_notes_id",
            "user_id",
            "growth_instrument_id",
            "version",
            "owner_id",
            "projects",
            "detail_notes",
        ]

        column_mapping = {
            "physical_sample_metadata": "Sample Metadata",
            "name": "Physical Sample Name",
            "last_updated": "Last Updated",
            "created_datetime": "Created Datetime",
            "id": "Physical Sample ID",
            "owner_name": "Owner",
            "target_material": "Target Material",
            "tool": "Growth Instrument",
            "num_data_items": "Data Items",
            "project_id": "Project ID",
            "project_name": "Project Name",
            "detail_note_content": "Sample Notes",
            "detail_note_last_updated": "Sample Notes Last Updated",
        }

        if len(samples):
            drop_cols = [col for col in columns_to_drop if col in samples.columns]
            samples = samples.drop(columns=drop_cols)

        samples = samples.rename(columns=column_mapping)

        desired_order = [
            "Physical Sample ID",
            "Physical Sample Name",
            "Project ID",
            "Project Name",
            "Target Material",
            "Sample Metadata",
            "Sample Notes",
            "Sample Notes Last Updated",
            "Growth Instrument",
            "Data Items",
            "Created Datetime",
            "Last Updated",
            "Owner",
        ]
        ordered_cols = [col for col in desired_order if col in samples.columns] + [
            col for col in samples.columns if col not in desired_order
        ]

        return samples[ordered_cols]

    def list_projects(self) -> DataFrame:
        """List projects available to the user."""
        data = self._get(sub_url="projects/")
        if data is None:
            return DataFrame(None)
        projects = DataFrame(data)

        if "detail_note" in projects.columns:
            projects["detail_note_content"] = projects["detail_note"].apply(
                lambda note: note.get("content") if isinstance(note, dict) else None
            )
            projects["detail_note_last_updated"] = projects["detail_note"].apply(
                lambda note: (
                    note.get("last_updated") if isinstance(note, dict) else None
                )
            )
            projects["detail_note_last_updated"] = projects[
                "detail_note_last_updated"
            ].apply(lambda v: None if (pd.isna(v) or v == "NaT") else v)

        columns_to_drop = [
            "owner_id",
            "detail_note",
        ]

        column_mapping = {
            "id": "Project ID",
            "last_updated": "Last Updated",
            "name": "Project Name",
            "physical_sample_count": "Physical Sample Count",
            "owner_name": "Owner",
            "detail_note_content": "Project Notes",
            "detail_note_last_updated": "Project Notes Last Updated",
        }

        if len(projects):
            drop_cols = [col for col in columns_to_drop if col in projects.columns]
            projects = projects.drop(columns=drop_cols)

        projects = projects.rename(columns=column_mapping)

        desired_order = [
            "Project ID",
            "Project Name",
            "Physical Sample Count",
            "Project Notes",
            "Project Notes Last Updated",
            "Last Updated",
            "Owner",
        ]
        ordered_cols = [col for col in desired_order if col in projects.columns] + [
            col for col in projects.columns if col not in desired_order
        ]

        return projects[ordered_cols]

    def get_physical_sample(
        self,
        physical_sample_id: str,
        *,
        include_organization_data: bool = True,
        align: bool | str = False,
        include_sample_metrics: bool = True,
    ) -> PhysicalSampleResult:
        """Get all data for a physical sample.

        Args:
            physical_sample_id: Identifier of the physical sample.
            include_organization_data: Whether to include organization data. Defaults to True.
            align: Whether to align timeseries data. If truthy, an aligned DataFrame is returned.
            include_sample_metrics: Whether to also fetch the sample-scoped computed
                timeseries results (``rheed_quality``, ``composition_metric``, …) and
                expose them on ``PhysicalSampleResult.sample_metrics``. Defaults to True.
                This is one extra request; set ``False`` to skip it. See
                :meth:`get_physical_sample_timeseries`.
        """
        physical_samples: list[dict] | None = self._get(  # type: ignore  # noqa: PGH003
            sub_url="physical_samples/",
            params={"physical_sample_id": physical_sample_id},
        )
        if physical_samples and not isinstance(physical_samples, list):
            physical_samples = [physical_samples]

        entries: list[dict] | None = self._get(  # type: ignore  # noqa: PGH003
            sub_url="data_entries/",
            params={
                "physical_sample_ids": [physical_sample_id],
                "include_organization_data": include_organization_data,
            },
        )
        if entries and not isinstance(entries, list):
            entries = [entries]

        data_ids = [e["data_id"] for e in entries] if entries else []

        results = self.get(data_ids=data_ids) if data_ids else []
        join_how = "outer"
        if isinstance(align, str):
            join_how = align

        ts_aligned = align_timeseries(results, how=join_how) if align else None

        non_timeseries = [
            r
            for r in results
            if not hasattr(r, "timeseries_data") or r.timeseries_data is None
        ]
        sample_name = (
            physical_samples[0].get("name")
            if physical_samples
            else entries[0].get("physical_sample_name")
            if entries
            else None
        )
        sample_id = physical_sample_id

        # Sample-scoped computed metrics live in a separate table reached by a
        # dedicated endpoint (not part of the per-data-item curated join above).
        # This is best-effort enrichment: it is default-enabled and must never
        # abort an otherwise-successful sample fetch (nor a ``get_project``
        # aggregation that loops over samples). A 404 (``_get`` -> None) simply
        # yields no metrics; any other HTTP error or transport failure is caught
        # and surfaced as a warning, leaving ``sample_metrics`` None. Callers who
        # need the metrics to fail loudly use :meth:`get_physical_sample_timeseries`.
        sample_metrics: DataFrame | None = None
        if include_sample_metrics:
            try:
                raw_metrics = self._get(
                    sub_url=f"physical_samples/{physical_sample_id}/timeseries/"
                )
                if raw_metrics is not None:
                    sample_metrics = physical_sample_timeseries_to_dataframe(
                        raw_metrics
                    )  # type: ignore[arg-type]
            except (ClientError, RequestException) as exc:
                warnings.warn(
                    f"Could not fetch sample metrics for physical sample "
                    f"'{physical_sample_id}': {exc}. Returning the sample without "
                    "them; call get_physical_sample_timeseries(...) directly to see "
                    "the error, or pass include_sample_metrics=False to skip this.",
                    stacklevel=2,
                )

        return PhysicalSampleResult(
            physical_sample_id=sample_id,
            physical_sample_name=sample_name,
            data_results=results,
            aligned_timeseries=ts_aligned,
            non_timeseries=non_timeseries,
            sample_metrics=sample_metrics,
        )

    def get_physical_sample_timeseries(
        self,
        physical_sample_id: str,
        *,
        property_names: list[str] | None = None,
    ) -> DataFrame:
        """Current sample-scoped computed timeseries results for a physical sample.

        Returns the latest row per property (``rheed_quality``,
        ``composition_metric``, …) from the ``physical_sample_timeseries_results``
        table — the outputs of per-sample DBOS workflows, content-addressed by
        their constituent ``data_id`` set. These are the headline "sample result,"
        distinct from :meth:`get_physical_sample`'s ``aligned_timeseries``, which
        only re-joins each constituent data item's own curated RHEED series.

        The series are returned faithfully (no scalar reduction): callers wanting a
        single number reduce the returned series themselves.

        Args:
            physical_sample_id: Identifier of the physical sample.
            property_names: Restrict the result to these properties, e.g.
                ``["rheed_quality"]``. Filtered client-side (the endpoint has no
                filter param yet). ``None`` (default) returns all properties.

        Returns:
            DataFrame: Long form — one row per (property, sample-point) — with
            columns ``property_name``, ``real_time_seconds``, ``value`` (float,
            ``NaN`` for gaps), ``result_id``, ``last_updated``, and
            ``generating_dbos_workflow_id``. Long (not wide) because distinct
            properties can have different axes, so a wide join on
            ``real_time_seconds`` would mis-align them. Per-property
            ``constituent_data_ids`` are in ``df.attrs["constituent_data_ids"]``.
            A sample with no sample-scoped metrics yields an empty DataFrame.

        Raises:
            ClientError: If the physical sample does not exist (404).
        """
        raw = self._get(sub_url=f"physical_samples/{physical_sample_id}/timeseries/")
        if raw is None:
            raise ClientError(
                f"No physical sample found with id '{physical_sample_id}' "
                "(physical_samples/{id}/timeseries/ returned 404).",
                status_code=404,
            )
        return physical_sample_timeseries_to_dataframe(  # type: ignore[arg-type]
            raw, property_names=property_names
        )

    def get_process_steps(self, physical_sample_id: str) -> DataFrame:
        """The physical sample's process steps — its temporal phases.

        A step groups the data items whose acquisition windows cluster together,
        so one sample's run splits into the phases it actually went through
        (e.g. a substrate anneal, then a growth, then a cooldown). Steps are the
        natural scope for a per-run report: the newest step is "this run", and
        the earlier ones are its history.

        Args:
            physical_sample_id: Identifier of the physical sample.

        Returns:
            DataFrame: One row per step ordered by ``step_index``, with columns
            ``step_index``, ``process_step_id``, ``name`` (the human/material
            label, ``None`` until set), ``start_unix_ms_utc`` /
            ``end_unix_ms_utc``, ``duration_seconds``, the tz-aware
            ``start_datetime`` / ``end_datetime``, ``n_data_ids``, ``data_ids``
            (tuple of the step's data items), and ``last_updated``. A sample
            whose steps have never been computed yields an empty DataFrame.

        Raises:
            ClientError: If the physical sample does not exist (404).
        """
        raw = self._get(sub_url=f"physical_samples/{physical_sample_id}/process_steps")
        if raw is None:
            raise ClientError(
                f"No physical sample found with id '{physical_sample_id}' "
                "(physical_samples/{id}/process_steps returned 404).",
                status_code=404,
            )
        return process_steps_to_dataframe(raw)  # type: ignore[arg-type]

    def get_spatial_annotations(
        self,
        physical_sample_id: str,
        *,
        property_name: str | None = None,
        char_source_type: str | None = None,
        x_range: tuple[float | None, float | None] = (None, None),
        y_range: tuple[float | None, float | None] = (None, None),
    ) -> DataFrame:
        """Spatially-resolved property values pinned to a sample's surface.

        Each annotation is one property measured at one position on the sample —
        an XPS composition ratio stepped across a wafer, a thickness from a
        mapped ellipsometry scan — which is what a spatial (wafer-map) view of a
        run is built from.

        Args:
            physical_sample_id: Identifier of the physical sample.
            property_name: Restrict to a single property, e.g. ``"sr_ti_ratio"``.
            char_source_type: Restrict to the technique that produced the values,
                e.g. ``"xps"``.
            x_range: Inclusive ``(min, max)`` bounding-box filter on ``coord_x``.
                The endpoint applies a coordinate filter only when *both* bounds
                are given, so a half-open range is ignored server-side.
            y_range: Inclusive ``(min, max)`` bounding-box filter on ``coord_y``,
                with the same both-bounds requirement as ``x_range``.

        Returns:
            DataFrame: One row per annotated point with columns
            ``annotation_id``, ``data_id``, ``char_source_type``,
            ``property_name``, ``property_value``, ``property_unit``,
            ``coord_x`` / ``coord_y`` / ``coord_z``, ``coord_ref_frame``,
            ``coord_units``, ``metadata``, and ``last_updated``. Sorted by
            property then position. A sample with no annotations — or a filter
            that matches none — yields an empty DataFrame.

        Raises:
            ClientError: If the physical sample does not exist (404).
        """
        raw = self._get(
            sub_url=f"physical_samples/{physical_sample_id}/annotations/",
            params={
                "property_name": property_name,
                "char_source_type": char_source_type,
                "x_min": x_range[0],
                "x_max": x_range[1],
                "y_min": y_range[0],
                "y_max": y_range[1],
            },
        )
        # An existing sample with no annotations returns ``[]``, which ``_get``
        # hands back as an empty list; only a missing sample 404s to ``None``.
        if raw is None:
            raise ClientError(
                f"No physical sample found with id '{physical_sample_id}' "
                "(physical_samples/{id}/annotations/ returned 404).",
                status_code=404,
            )
        return spatial_annotations_to_dataframe(raw)  # type: ignore[arg-type]

    def get_ai_summaries(self, data_ids: str | list[str]) -> DataFrame:
        """Agent-written summaries for one or more data items.

        The summary is generated asynchronously, so every requested data id gets
        a row carrying its ``task_status``: ``"available"`` when a summary
        exists, ``"pending"`` while the summarization workflow is still running,
        and ``"not_found"`` when neither is true. That makes an un-summarized
        item visible to a caller rendering a report rather than silently absent.

        Args:
            data_ids: Data ID or list of data IDs from the data catalogue.

        Returns:
            DataFrame: One row per requested data id, in request order, with
            columns ``data_id``, ``task_status``, ``summary_id``, ``content``
            (the prose summary), ``structured_content`` (the agent's full
            structured output), ``generation_model``, ``generation_timestamp``,
            ``user_feedback``, and ``workflow_id``. Summary-note columns are
            ``None`` for rows whose status is not ``"available"``.
        """
        if isinstance(data_ids, str):
            data_ids = [data_ids]

        # The endpoint is per-data-item, so fan the requests out rather than
        # walking them serially.
        with _make_progress(self.mute_bars, False) as progress:
            payloads = self._multi_thread(
                lambda data_id: self._get(sub_url=f"summary/{data_id}"),
                [{"data_id": data_id} for data_id in data_ids],
                progress,
                progress_description="Obtaining AI summaries",
            )

        return ai_summaries_to_dataframe(
            [
                ai_summary_row(data_id, payload)
                for data_id, payload in zip(data_ids, payloads, strict=True)
            ]
        )

    def get_project(
        self,
        project_id: str,
        *,
        include_organization_data: bool = True,
        align: bool | str = False,
    ) -> ProjectResult:
        """Get all data grouped by physical sample for a project.

        Args:
            project_id: Identifier of the project.
            include_organization_data: Whether to include organization data. Defaults to True.
            align: Whether to align timeseries at the project level. Defaults to False.
        """
        # Get physical samples associated with the project, then fetch data per sample.
        project_samples: list[dict] = (
            self._get(sub_url=f"projects/{project_id}/physical_samples") or []
        )
        if not project_samples:
            return ProjectResult(project_id, None, [], None)

        sample_results: list[PhysicalSampleResult] = []
        all_results: list = []
        for sample in project_samples:
            sid = sample.get("id")
            if not sid:
                continue
            # For project-level alignment we align once across all entries, so
            # skip per-sample alignment when align=True.
            sample_align = False if align else align
            sample_results.append(
                self.get_physical_sample(
                    sid,
                    include_organization_data=include_organization_data,
                    align=sample_align,
                )
            )
            if sample_results[-1].data_results:
                all_results.extend(sample_results[-1].data_results)

        project_aligned = None
        if align:
            project_aligned = align_timeseries(all_results, how="outer")

        project_name = None
        return ProjectResult(
            project_id=project_id,
            project_name=project_name,
            samples=sample_results,
            aligned_timeseries=project_aligned,
        )

    def _get_result_data(
        self,
        data_id: str,
        data_type: Literal[
            "xps",
            "xrd",
            "photoluminescence",
            "pl",
            "raman",
            "rheed_image",
            "rheed",
            "rheed_xscan",
            "metrology",
            "tool_state",
            "recipe",
            "optical",
            "ellipsometry",
        ],
        catalogue_entry: dict[str, Any] | None = None,
    ) -> (
        RHEEDVideoResult
        | RHEEDImageResult
        | XPSResult
        | PhotoluminescenceResult
        | RamanResult
        | XRDResult
        | OpticalResult
        | ToolStateResult
        | RecipeResult
        | EllipsometryResult
        | UnknownResult
        | None
    ):
        collected_dt = (
            catalogue_entry.get("collected_datetime") if catalogue_entry else None
        )

        if data_type == "xps":
            result: dict = self._get(sub_url=f"xps/{data_id}") or {}  # type: ignore  # noqa: PGH003

            return XPSResult(
                data_id=data_id,
                xps_id=result.get("xps_id"),
                binding_energies=result.get("binding_energies") or [],
                intensities=result.get("intensities") or [],
                predicted_composition=result.get("predicted_composition") or {},
                detected_peaks=result.get("detected_peaks") or [],
                elements_manually_set=bool(result.get("set_elements", False)),
                collected_datetime=collected_dt,
            )

        if data_type == "xrd":
            result = self._get(sub_url=f"xrd/{data_id}") or {}  # type: ignore  # noqa: PGH003
            return XRDResult(
                data_id=data_id,
                xrd_id=result.get("id"),
                two_theta=result.get("two_theta", []),
                intensities=result.get("intensities", []),
                detected_peaks=result.get("detected_peaks", []),
                wavelength_angstrom=result.get("wavelength_angstrom", 1.5406),
                two_theta_unit=result.get("two_theta_unit", "degrees"),
                spectral_metadata=result.get("spectral_metadata", {}),
                last_updated=result.get("last_updated"),
                collected_datetime=collected_dt,
            )

        if data_type in ("photoluminescence", "pl"):
            result = (
                self._get(  # type: ignore  # noqa: PGH003
                    sub_url=f"photoluminescence/{data_id}"
                )
                or {}
            )
            return PhotoluminescenceResult(
                data_id=data_id,
                photoluminescence_id=result.get(
                    "photoluminescence_id", result.get("id")
                ),
                energies=result.get("energies", []),
                intensities=result.get("intensities", []),
                detected_peaks=result.get("detected_peaks") or [],
                last_updated=result.get("last_updated"),
                collected_datetime=collected_dt,
            )

        if data_type == "raman":
            result = self._get(sub_url=f"raman/{data_id}") or {}  # type: ignore  # noqa: PGH003
            return RamanResult(
                data_id=data_id,
                raman_id=result.get("raman_id", result.get("id")),
                raman_shift=result.get("energies", result.get("wavenumbers", [])),
                intensities=result.get("intensities", []),
                detected_peaks=result.get("detected_peaks") or [],
                last_updated=result.get("last_updated"),
                collected_datetime=collected_dt,
            )

        if data_type == "rheed_image":
            result_obj = _get_rheed_image_result(self, data_id)
            if result_obj is not None:
                result_obj.collected_datetime = collected_dt
            return result_obj

        if data_type in [
            "rheed",
            # A backend that predates the unified RHEED type still catalogues
            # entries under these two names; both resolve to the same provider
            # below. Whether the stage turned is read from the stored per-view
            # rpm, not from which name the entry happens to carry.
            "rheed_stationary",
            "rheed_rotating",
            "rheed_xscan",
            "metrology",
            "tool_state",
            "recipe",
            "optical",
            "ellipsometry",
        ]:
            # Each data_type resolves to its own provider/endpoint. Legacy
            # "metrology" catalogue entries map to the canonical tool-state
            # provider. Recipe remains distinct on its own endpoint.
            timeseries_type = "rheed" if "rheed" in data_type else data_type
            provider = get_provider(timeseries_type)

            # Get timeseries data
            raw = provider.fetch_raw(self, data_id)
            ts_df = provider.to_dataframe(raw)

            result_obj = provider.build_result(self, data_id, data_type, ts_df)
            if catalogue_entry:
                # Store upload datetime for alignment fallback when only relative time is available.
                upload_dt = catalogue_entry.get("upload_datetime")
                if upload_dt:
                    result_obj.upload_datetime = upload_dt
            result_obj.collected_datetime = collected_dt
            return result_obj

        # Fallback for unknown/unsupported data types
        warnings.warn(
            f"Unrecognized data_type '{data_type}' for data_id '{data_id}'; "
            "returning UnknownResult. The SDK may be out of date — consider upgrading.",
            stacklevel=3,
        )
        return UnknownResult(
            data_id=data_id,
            data_type=data_type,
            catalogue_entry=catalogue_entry,
            collected_datetime=collected_dt,
        )

    _UUID_RE = re.compile(
        r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
    )

    @staticmethod
    def _find_physical_sample_named(
        samples_df: DataFrame, name: str
    ) -> tuple[str, str] | None:
        """(id, name) of the sample whose trimmed name matches ``name``, ignoring case."""
        # An org with no samples lists as a DataFrame without columns.
        if samples_df.empty:
            return None
        names_lower = samples_df["Physical Sample Name"].str.strip().str.lower()
        match = samples_df[names_lower == name.lower()]
        if match.empty:
            return None
        return match.iloc[0]["Physical Sample ID"], match.iloc[0][
            "Physical Sample Name"
        ]

    @staticmethod
    def _taken_physical_sample_id(error: Exception) -> str | None:
        """The existing sample's id when ``error`` is the server's 409 for a name already
        taken in the org."""
        if not isinstance(error, ClientError) or error.status_code != 409:
            return None
        try:
            body = json.loads(error.response_text or "")
        except ValueError:
            return None
        detail = body.get("detail") if isinstance(body, dict) else None
        return detail.get("physical_sample_id") if isinstance(detail, dict) else None

    def _resolve_physical_sample(self, physical_sample: str) -> tuple[str, str]:
        """Resolve a physical sample name or UUID to (id, name).

        If UUID: look up existing sample, error if not found.
        If name: case-insensitive match, auto-create if not found.

        Creating a sample races when several uploads or streams start at once with the
        same new name: every caller sees it missing and POSTs it. The server lets the
        first through and answers the rest with 409 and the winner's id. Any other failed
        create re-lists the samples and takes the one that now exists, failing only if it
        is still missing.

        Returns:
            Tuple of (physical_sample_id, physical_sample_name).
        """
        physical_sample = physical_sample.strip()
        if not physical_sample:
            raise ClientError("physical_sample cannot be empty")

        samples_df = self.list_physical_samples()

        if self._UUID_RE.match(physical_sample):
            match = samples_df[samples_df["Physical Sample ID"] == physical_sample]
            if match.empty:
                raise ClientError(
                    f"Physical sample with id '{physical_sample}' not found"
                )
            return physical_sample, match.iloc[0]["Physical Sample Name"]

        existing = self._find_physical_sample_named(samples_df, physical_sample)
        if existing is not None:
            return existing

        try:
            resp: dict = self._post_or_put(  # type: ignore  # noqa: PGH003
                method="POST",
                sub_url="physical_samples/",
                body={"name": physical_sample},
            )
        except (ClientError, RequestException) as create_err:
            taken_id = self._taken_physical_sample_id(create_err)
            if taken_id is not None:
                return taken_id, physical_sample
            try:
                existing = self._find_physical_sample_named(
                    self.list_physical_samples(), physical_sample
                )
            except (ClientError, RequestException):
                existing = None
            if existing is None:
                raise create_err
            return existing
        return resp["id"], physical_sample

    def _resolve_project(self, project: str) -> tuple[str, str]:
        """Resolve a project name or UUID to (id, name).

        Unlike ``_resolve_physical_sample``, this does **not** auto-create
        missing projects (no SDK-exposed create endpoint). Raises ``ClientError``
        if the project cannot be found.
        """
        project = project.strip()
        if not project:
            raise ClientError("project cannot be empty")

        projects_df = self.list_projects()
        if not len(projects_df):
            raise ClientError(f"Project '{project}' not found")

        if self._UUID_RE.match(project):
            match = projects_df[projects_df["Project ID"] == project]
            if match.empty:
                raise ClientError(f"Project with id '{project}' not found")
            return project, match.iloc[0]["Project Name"]

        names_lower = projects_df["Project Name"].str.strip().str.lower()
        mask = names_lower == project.lower()
        match = projects_df[mask]
        if match.empty:
            raise ClientError(f"Project '{project}' not found")
        return match.iloc[0]["Project ID"], match.iloc[0]["Project Name"]

    def _add_sample_to_project(
        self, project_id: str, physical_sample_id: str, set_active: bool = True
    ) -> None:
        """POST a physical sample onto a project's tracking-samples list.

        Mirrors the streamer-side
        ``POST /projects/{id}/configuration/tracking_samples`` call.
        """
        _retry_client_call(
            self._post_or_put,
            method="POST",
            sub_url=f"projects/{project_id}/configuration/tracking_samples",
            body={
                "physical_sample_id": physical_sample_id,
                "set_active": set_active,
            },
        )

    def upload(
        self,
        files: list[str | BinaryIO],
        physical_sample: str | None = None,
        project: str | None = None,
        data_type: UploadDataType | None = None,
    ) -> list[str]:
        """Upload and process files.

        Args:
            files (list[str | BinaryIO]): List containing string paths to files, or BinaryIO objects from ``open``.
            physical_sample (str | None): Physical sample name or UUID to link uploads to.
                If a name is given and no matching sample exists, one is created automatically.
            project (str | None): Project name or UUID to associate the uploads with. The
                project must already exist (the SDK does not auto-create projects). When
                provided, ``physical_sample`` is required so the sample can be added to
                the project's tracking list via
                ``POST /projects/{id}/configuration/tracking_samples``.
            data_type (UploadDataType | None): The type of data every file in this call
                holds, such as ``"optical"``, ``"rheed"``, ``"tool_state"`` or ``"xps"``.
                AtomCloud then catalogues and analyses the files as that type instead of
                classifying them itself. Every file of a zip archive takes this type.
                ``"rheed"`` covers images and videos; AtomCloud tells them apart by
                extension. ``"unknown"`` stores the files without analysing them.
                ``"metrology"`` and ``"pl"`` are accepted as aliases of ``"tool_state"``
                and ``"photoluminescence"``. AtomCloud does not check a single file's
                extension against the declared type, so a file whose format the type's
                analysis cannot read is catalogued as that type and its analysis fails.
                Defaults to None, which lets AtomCloud classify each file.

        Returns:
            list[str]: Data IDs assigned to the uploaded files.

        Raises:
            ClientError: If ``data_type`` is not one of the types above.
        """
        chunk_size = _UPLOAD_PART_SIZE

        data_stream = None if data_type is None else _upload_data_stream(data_type)

        if project is not None and physical_sample is None:
            raise ClientError(
                "`project` requires `physical_sample` so the sample can be added "
                "to the project's tracking list."
            )

        # Resolve physical sample before uploading so we fail fast on bad input
        metadata_body: dict[str, str] | None = None
        ps_id: str | None = None
        if physical_sample is not None:
            ps_id, ps_name = self._resolve_physical_sample(physical_sample)
            metadata_body = {
                "physical_sample_id": ps_id,
                "physical_sample_name": ps_name,
            }

        # Resolve project up-front so we fail fast on a bad project name/UUID
        project_id: str | None = None
        if project is not None:
            project_id, _ = self._resolve_project(project)
            if ps_id is None:  # guarded above; defensive against future refactors
                raise ClientError(
                    "`project` requires `physical_sample` so the sample can be added "
                    "to the project's tracking list."
                )
            self._add_sample_to_project(project_id, ps_id)

        if data_stream is not None:
            metadata_body = {**(metadata_body or {}), "data_stream": data_stream}

        # Check to make sure list is valid and get pre-signed URL nums
        file_data = []
        for file in files:
            if isinstance(file, str):
                path = normalize_path(file)
                if not (path.exists() and path.is_file()):
                    raise ClientError(f"{path} is not a file or does not exist")

                # Calculate number of URLs needed for this file
                file_size = path.stat().st_size
                num_urls = -(-file_size // chunk_size)  # Ceiling division
                file_name = path.name

            else:
                # Handle BinaryIO objects
                file.seek(0, 2)  # Seek to the end of the file
                file_size = file.tell()
                file.seek(0)  # Seek back to the beginning of the file
                num_urls = -(-file_size // chunk_size)  # Ceiling division
                file_name = file.name

            file_data.append(
                {
                    "num_urls": num_urls,
                    "file_name": file_name,
                    "file_size": file_size,
                    "file_path": file,
                }
            )

        def __upload_file(
            file_info: dict[
                Literal["num_urls", "file_name", "file_size", "file_path"], int | str
            ],
        ) -> str:
            num_parts = int(file_info["num_urls"])
            file_size = int(file_info["file_size"])
            # A multipart upload carries each part's SHA-256: AtomCloud signs them into the
            # part URLs, and S3 refuses a part whose bytes do not match.
            checksums = (
                [
                    _part_sha256(
                        file_info["file_path"],  # type: ignore  # noqa: PGH003
                        part * chunk_size,
                        min(chunk_size, file_size - part * chunk_size),
                    )
                    for part in range(num_parts)
                ]
                if num_parts > 1
                else None
            )
            body = (
                {**(metadata_body or {}), "checksums": checksums}
                if checksums
                else metadata_body
            )
            url_data: list[dict[str, str | int]] = _retry_client_call(
                self._post_or_put,
                method="POST",
                sub_url="data_entries/raw_data/staged/upload_urls/",
                params={
                    "original_filename": file_info["file_name"],
                    "num_parts": num_parts,
                    "staging_type": "core",
                },
                body=body,
            )  # type: ignore  # noqa: PGH003

            # Iterate through data structure above and upload file using multi-part S3 urls. Multithread appropriately.
            # build kwargs_list using only serializable bits:
            kwargs_list = []
            for part in url_data:
                part_no = int(part["part"]) - 1
                offset = part_no * chunk_size
                length = min(chunk_size, file_size - offset)
                kwargs_list.append(
                    {
                        "method": "PUT",
                        "sub_url": "",
                        "params": None,
                        "base_override": part["url"],
                        "file_path": file_info["file_path"],
                        "offset": offset,
                        "length": length,
                        "checksum": checksums[part_no] if checksums else None,
                    }
                )

            def __upload_chunk(
                method: Literal["PUT", "POST"],
                sub_url: str,
                params: dict[str, Any] | None,
                base_override: str,
                file_path: Path,
                offset: int,
                length: int,
                checksum: str | None,
            ) -> Any:
                slice_obj = _FileSlice(file_path, offset, length)
                headers = {"Content-Length": str(length)}
                if checksum:
                    headers["x-amz-checksum-sha256"] = checksum
                return self._post_or_put(
                    method=method,
                    sub_url=sub_url,
                    params=params,
                    body=slice_obj,  # type: ignore  # noqa: PGH003
                    deserialize=False,
                    return_headers=True,
                    base_override=base_override,
                    headers=headers,
                )

            etag_data = self._multi_thread(
                __upload_chunk,
                kwargs_list=kwargs_list,
                progress_bar=progress,
                progress_description=f"[red]{file_info['file_name']}",
                progress_kwargs={
                    "show_percent": True,
                    "show_total": False,
                    "show_spinner": False,
                    "pad": "",
                },
                transient=True,
            )

            # Complete multipart upload *only* if the backend issued an upload_id
            first_part = url_data[0]
            upload_id = first_part.get("upload_id")
            if upload_id:
                etag_body = [
                    {"ETag": entry["ETag"], "PartNumber": i + 1}
                    | ({"ChecksumSHA256": checksums[i]} if checksums else {})
                    for i, entry in enumerate(etag_data)
                ]
                _retry_client_call(
                    self._post_or_put,
                    method="POST",
                    sub_url="data_entries/raw_data/staged/upload_urls/complete/",
                    params={"staging_type": "core"},
                    body={
                        "upload_id": upload_id,
                        "new_filename": first_part["new_filename"],
                        "etag_data": etag_body,
                    },
                )

            return str(first_part["data_id"])

        data_ids: list[str] = []
        main_task = None
        file_count = len(file_data)
        with _make_progress(self.mute_bars, False) as progress:
            if not progress.disable:
                main_task = progress.add_task(
                    "Uploading files…",
                    total=file_count,
                    show_percent=False,
                    show_total=True,
                    show_spinner=True,
                    pad="",
                )

            max_workers = min(8, len(file_data))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(__upload_file, file_info): file_info  # type: ignore  # noqa: PGH003
                    for file_info in file_data
                }
                for future in as_completed(futures):
                    data_ids.append(future.result())
                    if main_task is not None:
                        progress.update(main_task, advance=1, refresh=True)

        return data_ids

    def download(
        self,
        data_ids: str | list[str],
        dest_dir: str | Path | None = None,
        data_type: Literal["raw", "processed"] = "processed",
    ):
        """
        Download raw or processed files for any data type to disk.

        Works for every data_type the platform stores (RHEED video, XPS / XRD /
        PL / Raman / optical / tool-state / ellipsometry / etc.) — the underlying
        ``data_entries/{raw_data|processed_data}/{data_id}`` endpoint is
        data-type-agnostic and returns whatever file format the backend has on
        record.

        Args:
            data_ids (str | list[str]): One or more data IDs from the data catalogue.
            dest_dir (str | Path | None): Directory to write the files to.
                Defaults to the current working directory.
            data_type (Literal["raw", "processed"]): Whether to download raw or processed data.
        """
        chunk_size: int = 20 * 1024 * 1024  # 20 MiB read chunks

        # Normalise inputs
        if isinstance(data_ids, str):
            data_ids = [data_ids]
        if dest_dir is None:
            dest_dir = Path.cwd()
        else:
            dest_dir = Path(dest_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)

        def __download_one(data_id: str) -> None:
            # 1) Resolve the presigned URL -------------------------------------
            url_type = "raw_data" if data_type == "raw" else "processed_data"
            try:
                meta: dict = self._get(  # type: ignore  # noqa: PGH003
                    sub_url=f"data_entries/{url_type}/{data_id}",
                    params={"return_as": "url-download"},
                )
            except ClientError as err:
                if err.status_code in {400, 410, 422}:
                    raise ClientError(
                        f"No processed data found for data_id '{data_id}'"
                    ) from err
                raise
            if not meta or "url" not in meta:
                raise ClientError(f"No processed data found for data_id '{data_id}'")

            url = meta["url"]
            file_name = (
                meta.get("file_name") or f"{data_id}.{meta.get('file_format', 'mp4')}"
            )
            target = dest_dir / file_name  # type: ignore # noqa: PGH003

            # 2) Open the stream *once* (HEAD not allowed)
            with self._session.get(  # type: ignore  # noqa: PGH003
                url, stream=True, allow_redirects=True, timeout=30
            ) as resp:
                resp.raise_for_status()

                # Attempt to read the size from **this** GET response
                total_size = int(resp.headers.get("Content-Length", 0))

                # 3) Create a nested bar for this file
                if total_size:  # we know the size → percent bar
                    bar_id = progress.add_task(
                        f"[red]{file_name}",
                        total=total_size,
                        show_percent=True,
                        show_total=False,
                        show_spinner=False,
                        pad="",
                    )
                else:  # unknown size → indeterminate spinner
                    bar_id = progress.add_task(
                        f"[red]{file_name}",
                        total=None,
                        show_percent=False,
                        show_total=False,
                        show_spinner=True,
                        pad="",
                    )

                # 4) Stream the bytes to disk with updates
                with Path.open(target, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size):
                        if chunk:  # filter out keep-alive
                            fh.write(chunk)
                            progress.update(bar_id, advance=len(chunk))

        # Download files
        with _make_progress(self.mute_bars, False) as progress:
            # master bar
            master_task = None
            if not progress.disable:
                master_task = progress.add_task(
                    "Downloading files…",
                    total=len(data_ids),
                    show_percent=False,
                    show_total=True,
                    show_spinner=True,
                    pad="",
                )

            # thread-pool for concurrent downloads
            max_workers = min(8, len(data_ids))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(__download_one, did): did for did in data_ids}
                for fut in as_completed(futures):
                    # propagate any exceptions early
                    fut.result()
                    if master_task is not None:
                        progress.update(master_task, advance=1, refresh=True)

    def download_videos(
        self,
        data_ids: str | list[str],
        dest_dir: str | Path | None = None,
        data_type: Literal["raw", "processed"] = "processed",
    ):
        """Deprecated alias for :meth:`download`. Kept for backwards compatibility."""
        warnings.warn(
            "Client.download_videos is deprecated; use Client.download instead. "
            "It is data-type-agnostic and works for every supported file type.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.download(data_ids=data_ids, dest_dir=dest_dir, data_type=data_type)

    # -------------------------------------------------------------------------
    # Growth Instrument Management
    # -------------------------------------------------------------------------

    def list_growth_instruments(self) -> list[dict[str, Any]]:
        """List the tools (instruments) in the user's organization.

        Instruments are called tools in AtomCloud. They include process tools
        (MBE, CVD, ...) and measurement instruments (RHEED, XPS, SEM, ...).

        Returns:
            list[dict]: One dict per tool, with keys including:
                - id (str): Unique tool ID (a UUID)
                - legacy_id (int | None): The integer id the instrument had before
                  instruments took UUIDs; None for instruments created since
                - name (str): Display name
                - tool_type (str): Tool type (mbe, cvd, rheed, xps, ...)
                - manufacturer (str): Manufacturer name
                - model (str): Model name
                - make_id (int): ID of the tool's make
                - tool_metadata (dict): Label, serial number and other metadata
                - host_tool_id (str | None): The process tool a measurement
                  instrument is mounted on, such as the chamber of a RHEED system
                - user_id, user_name (str | None): The creator; None once the
                  creator's account is deleted

            The keys from before the rename (``synth_source_id``, ``source_name``,
            ``synth_source_type``, ``source_makes_id``, ``source_metadata``,
            ``source_model``, ``source_manufacturer``) still read, with a
            :class:`DeprecationWarning`.

        Example:
            >>> instruments = client.list_growth_instruments()
            >>> for inst in instruments:
            ...     print(f"{inst['id']}: {inst['name']}")
        """
        result = self._get(sub_url="instruments/synthesis")
        return [as_tool(tool) for tool in result] if result else []

    def create_growth_instrument(
        self,
        label: str,
        name: str,
        instrument_type: ToolType,
        serial_id: str | None = None,
        host_tool_id: str | None = None,
    ) -> str:
        """Create a new tool (instrument).

        Args:
            label: Display name for the tool (e.g., "Main MBE").
            name: Manufacturer and model (e.g., "Veeco GEN10").
            instrument_type: Type of tool: a process tool (``"mbe"``, ``"cvd"``,
                ...) or a measurement instrument (``"rheed"``, ``"xps"``, ...).
            serial_id: Optional serial number or identifier.
            host_tool_id: ID (a UUID) of the process tool a measurement instrument
                is mounted on, such as the chamber of a RHEED system.

        Returns:
            str: The ID (a UUID) of the created tool.

        Example:
            >>> instrument_id = client.create_growth_instrument(
            ...     label="Main MBE",
            ...     name="Veeco GEN10",
            ...     instrument_type="mbe",
            ...     serial_id="SN-12345",
            ... )
        """
        body = {
            "label": label,
            "name": name,
            "type": instrument_type,
            "serial_id": serial_id,
        }
        if host_tool_id is not None:
            body["host_tool_id"] = host_tool_id
        result = self._post_or_put(
            method="POST",
            sub_url="instruments/synthesis",
            body=body,
        )
        return as_tool(result)["id"]

    def delete_growth_instrument(
        self, tool_id: str | None = None, *, synth_source_id: str | None = None
    ) -> None:
        """Delete a tool (instrument).

        Args:
            tool_id: ID (a UUID) of the tool to delete.
            synth_source_id: Deprecated name for ``tool_id``.

        Raises:
            ClientError: If the tool is not found or not accessible.

        Example:
            >>> client.delete_growth_instrument(tool_id=instrument_id)
        """
        if synth_source_id is not None:
            if tool_id is not None:
                raise TypeError(
                    "Pass tool_id or its deprecated name synth_source_id, not both."
                )
            warnings.warn(
                "delete_growth_instrument(synth_source_id=...) is deprecated; "
                "use tool_id=... instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            tool_id = synth_source_id
        if tool_id is None:
            raise TypeError("delete_growth_instrument() needs a tool_id.")
        self._delete(
            sub_url="instruments/synthesis",
            params={"synthesis_instrument_ids": tool_id},
        )
