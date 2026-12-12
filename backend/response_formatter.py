from copy import deepcopy


IMAGE_FILES = {
    "preprocessed_image": "preprocessed.png",
    "original_heatmap": "original_heatmap.png",
    "original_overlay": "original_overlay.png",
    "masked_heatmap": "masked_heatmap.png",
    "masked_overlay": "masked_overlay.png",
    "retinal_mask": "retinal_mask.png"
}


def format_prediction_response(result):

    response = deepcopy(result)
    response.pop("result_file", None)

    prediction_id = response.get("prediction_id")
    xai = response.get("explainable_ai")

    if isinstance(xai, dict):

        for key, filename in IMAGE_FILES.items():

            xai.pop(key, None)

            if prediction_id:
                xai[key] = (
                    f"/gradcam/{prediction_id}/{filename}"
                )

    return response


def format_report_response(report):

    response = deepcopy(report)

    report_id = response.get("report_id")
    prediction_id = response.get("prediction_id")
    language = response.get("language", "en")

    response.pop("text_file", None)
    response.pop("json_file", None)

    overlay = response.pop("gradcam_overlay", None)

    if prediction_id and overlay:
        response["gradcam_overlay"] = (
            f"/gradcam/{prediction_id}/masked_overlay.png"
        )

    if report_id:

        response["download_urls"] = {
            "txt": (
                f"/reports/{report_id}/download"
                f"?language={language}&file_format=txt"
            ),
            "json": (
                f"/reports/{report_id}/download"
                f"?language={language}&file_format=json"
            )
        }

    return response