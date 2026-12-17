import os
import warnings

from pydicom.dataset import Dataset
from pydicom.filereader import dcmread

from pyconvert.rt_utils.utils import SOPClassUID

from . import ds_helper, image_helper
from .rtstruct import RTSTRUCT


class RTSTRUCTBuilder:
    """
    Class to help facilitate the two ways in one can instantiate the RTSTRUCT wrapper
    """

    @staticmethod
    def create_new(dicom_series_path: str) -> RTSTRUCT:
        """
        Method to generate a new rt struct from a DICOM series (assumes only one series in path)
        """
        for file in os.listdir(dicom_series_path):
            if file.endswith(".dcm"):
                ds = dcmread(os.path.join(dicom_series_path, file))
                if ds.SOPClassUID == SOPClassUID.CT_IMAGE_STORAGE:
                    series_uid = ds.SeriesInstanceUID
                    break

        series_data = image_helper.load_sorted_image_series(dicom_series_path, series_uid)
        ds = ds_helper.create_rtstruct_dataset(series_data)
        return RTSTRUCT(series_data, ds)

    @staticmethod
    def create_from(
        dicom_series_path: str,
        rt_struct_path: str,
        warn_only: bool = False,
        series_data: list[Dataset] | None = None,
    ) -> RTSTRUCT:
        """
        Method to load an existing rt struct, given related DICOM series and existing rt struct
        """

        ds = dcmread(rt_struct_path)
        if series_data is None:
            series_uid = (
                ds.ReferencedFrameOfReferenceSequence[0]
                .RTReferencedStudySequence[0]
                .RTReferencedSeriesSequence[0]
                .SeriesInstanceUID
            )
            series_data = image_helper.load_sorted_image_series(dicom_series_path, series_uid)
        RTSTRUCTBuilder.validate_rtstruct(ds)
        RTSTRUCTBuilder.validate_rtstruct_series_references(ds, series_data, warn_only)

        # TODO (rtutils): create new frame of reference? Right now we assume the last frame of reference created is suitable  # noqa: E501
        return RTSTRUCT(series_data, ds)

    @staticmethod
    def validate_rtstruct(ds: Dataset):
        """
        Method to validate a dataset is a valid RTSTRUCT containing the required fields
        """

        if (
            ds.SOPClassUID != SOPClassUID.RTSTRUCT
            or not hasattr(ds, "ROIContourSequence")
            or not hasattr(ds, "StructureSetROISequence")
            or not hasattr(ds, "RTROIObservationsSequence")
        ):
            raise Exception("Please check that the existing RTSTRUCT is valid")

    @staticmethod
    def validate_rtstruct_series_references(
        ds: Dataset, series_data: list[Dataset], warn_only: bool = False
    ):
        """
        Method to validate RTSTRUCT only references dicom images found within the input series_data
        """
        series_sops = {series.SOPInstanceUID for series in series_data}
        for refd_frame_of_ref in ds.ReferencedFrameOfReferenceSequence:
            # Study sequence references are optional so return early if it does not exist
            if "RTReferencedStudySequence" not in refd_frame_of_ref:
                return

            for rt_refd_study in refd_frame_of_ref.RTReferencedStudySequence:
                for rt_refd_series in rt_refd_study.RTReferencedSeriesSequence:
                    for contour_image in rt_refd_series.ContourImageSequence:
                        if contour_image.ReferencedSOPInstanceUID not in series_sops:
                            RTSTRUCTBuilder._report_missing_contour_image(contour_image, warn_only)

    @staticmethod
    def validate_contour_image_in_series_data(
        contour_image: Dataset, series_data: list[Dataset], warning_only: bool = False
    ):
        """
        Method to validate that the ReferencedSOPInstanceUID of a given contour image exists within
        the series data
        """
        for series in series_data:
            if contour_image.ReferencedSOPInstanceUID == series.SOPInstanceUID:
                return

        RTSTRUCTBuilder._report_missing_contour_image(contour_image, warning_only)

    @staticmethod
    def _report_missing_contour_image(contour_image: Dataset, warning_only: bool = False):
        msg = (
            f"Loaded RTSTRUCT references image(s) that are not contained in input series data. "
            f"Problematic image has SOP Instance Id: {contour_image.ReferencedSOPInstanceUID}"
        )
        if warning_only:
            warnings.warn(msg, stacklevel=2)
        else:
            raise Exception(msg)
