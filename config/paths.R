# Use the same defaults and overrides as Bash and Python.
path_script <- if (file.exists("access_paths.py")) "access_paths.py" else "../access_paths.py"
settings <- system2("python3", path_script, stdout = TRUE)
if (length(settings) == 0 || !is.null(attr(settings, "status"))) {
    stop("Run the notebook from the checkout or its pipeline directory with python3 on PATH.")
}
paths <- strsplit(settings, "\t", fixed = TRUE)
paths <- setNames(vapply(paths, `[[`, "", 2L), vapply(paths, `[[`, "", 1L))
macs2_path <- function() {
    executable <- Sys.getenv("ACCESS_ATAC_MACS2", unset = Sys.which("macs2"))
    if (!nzchar(executable) || file.access(executable, 1L) != 0L) {
        stop("Put macs2 on PATH or set ACCESS_ATAC_MACS2 to its full executable path.")
    }
    normalizePath(executable, mustWork = TRUE)
}
