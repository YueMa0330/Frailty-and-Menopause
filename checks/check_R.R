cat(R.version.string, "\n")
for (pkg in c("survival", "cmprsk")) {
  if (!requireNamespace(pkg, quietly = TRUE)) stop(paste("Install R package", pkg))
  cat(pkg, as.character(packageVersion(pkg)), "\n")
}
