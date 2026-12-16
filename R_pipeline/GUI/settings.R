# ============================================================================
# settings.R  —  Accounts, drivers and cameras of the company (three files in data/).
#                They are changed in the dashboard (MANAGE tab); nobody has to edit them by hand.
# ============================================================================
USERS_FILE   <- file.path(ROOT, "data", "users.csv")
DRIVERS_FILE <- file.path(ROOT, "data", "drivers.csv")
CAMERAS_FILE <- file.path(ROOT, "data", "cameras.csv")
FACES_DIR    <- file.path(ROOT, "app", "faces_images")

USER_COLS   <- c("username", "password", "role", "driver_id")
DRIVER_COLS <- c("Driver_ID", "Nickname", "Condition", "Glasses", "Created")  # as in session_setup.py
CAMERA_COLS <- c("Camera_Name", "Source", "Driver_ID")     # empty Driver_ID = every driver may use it
CONDITIONS  <- c("none", "diabetes", "heart", "epilepsy")  # as in escalation.py

# Goes up with every change: all open dashboards refresh their lists
SETTINGS_CHANGED <- reactiveVal(0)

# --- Read / write -----------------------------------------------------------
read_settings <- function(file, cols) {
  want <- tolower(cols)
  d <- if (file.exists(file))
    clean_names(suppressWarnings(read.csv(file, colClasses = "character", na.strings = "",
                                          fileEncoding = "UTF-8-BOM")))
  else data.frame()
  for (n in setdiff(want, names(d))) d[[n]] <- rep(NA_character_, nrow(d))
  d[, want, drop = FALSE]
}

# Write next to it, then swap: a crash cannot leave half a file
write_settings <- function(d, file, cols) {
  names(d) <- cols
  tmp <- paste0(file, ".tmp")
  write.csv(d, tmp, row.names = FALSE, na = "", fileEncoding = "UTF-8")
  if (!suppressWarnings(file.rename(tmp, file)))
    stop("Cannot save ", basename(file), ". Is it open in Excel?")
  SETTINGS_CHANGED(isolate(SETTINGS_CHANGED()) + 1)
}

# `row`: one value per column, in the order of `cols`
add_row <- function(file, cols, row) {
  new <- as.data.frame(as.list(setNames(as.character(row), tolower(cols))), stringsAsFactors = FALSE)
  write_settings(rbind(read_settings(file, cols), new), file, cols)
}

users_table   <- function() read_settings(USERS_FILE,   USER_COLS)
drivers_table <- function() read_settings(DRIVERS_FILE, DRIVER_COLS)
cameras_table <- function() read_settings(CAMERAS_FILE, CAMERA_COLS)

has_admin <- function() any(users_table()$role %in% "admin")

# --- Passwords: only a salted bcrypt hash is stored --------------------------
HASH_ROUNDS <- 32L
to_hex   <- function(x) paste(as.character(x), collapse = "")
from_hex <- function(x) as.raw(strtoi(substring(x, seq(1, nchar(x), 2), seq(2, nchar(x), 2)), 16))

hash_password <- function(password, salt = openssl::rand_bytes(16), rounds = HASH_ROUNDS) {
  key <- openssl::bcrypt_pbkdf(charToRaw(enc2utf8(password)), salt, rounds = rounds, size = 32L)
  paste("bcrypt", rounds, to_hex(salt), to_hex(key), sep = "$")
}

is_hashed <- function(x) !is.na(x) & grepl("^bcrypt\\$[0-9]+\\$[0-9a-f]+\\$[0-9a-f]+$", x)

password_ok <- function(password, stored) {
  if (!is_hashed(stored)) return(FALSE)
  p <- strsplit(stored, "$", fixed = TRUE)[[1]]
  identical(hash_password(password, from_hex(p[3]), as.integer(p[2])), stored)
}

# --- Rules for new entries (the messages are shown to the user) --------------
check_password <- function(password) {
  if (!isTRUE(nchar(password) >= 8)) stop("The password needs at least 8 characters.")
  if (nchar(password) > 200) stop("The password is too long.")
}

check_username <- function(username) {
  if (!grepl("^[A-Za-z0-9._@-]{3,60}$", username))
    stop("Username: 3 or more letters, digits or . _ @ - (no spaces).")
  if (tolower(username) %in% tolower(users_table()$username))
    stop("The username '", username, "' is already taken.")
}

clean_text <- function(x, what) {
  x <- trimws(gsub("[[:cntrl:]]", " ", x))
  if (!nzchar(x) || nchar(x) > 60) stop(what, ": write 1 to 60 characters.")
  x
}

# --- Accounts ---------------------------------------------------------------
add_account <- function(username, password, role, driver_id = NA) {
  username <- trimws(username)
  check_username(username); check_password(password)
  add_row(USERS_FILE, USER_COLS, c(username, hash_password(password), role, driver_id))
}

set_password <- function(username, password) {
  check_password(password)
  u <- users_table(); i <- which(u$username == username)
  if (length(username) != 1 || length(i) != 1) stop("Account not found.")
  u$password[i] <- hash_password(password)
  write_settings(u, USERS_FILE, USER_COLS)
}

remove_admin <- function(username) {
  u <- users_table(); i <- which(u$username == username & u$role %in% "admin")
  if (length(i) == 0) stop("Account not found.")
  if (sum(u$role %in% "admin") <= 1) stop("The last admin cannot be removed.")
  write_settings(u[-i, ], USERS_FILE, USER_COLS)
}

# --- Drivers ----------------------------------------------------------------
# Never an ID that was used before: a new driver must not get the sessions of an old one
next_driver_id <- function() {
  ids <- c(drivers_table()$driver_id, users_table()$driver_id, session_owner(list_sessions()),
           as.character(load_session_info()$driver_id),
           basename(list.dirs(FACES_DIR, recursive = FALSE)))
  n <- as.integer(sub("^D", "", grep("^D[0-9]+$", ids, value = TRUE)))
  paste0("D", max(c(0L, n)) + 1L)
}

add_driver <- function(name, condition, glasses, username, password) {
  name <- clean_text(name, "Name"); username <- trimws(username)
  if (!isTRUE(condition %in% CONDITIONS)) stop("Choose a health profile from the list.")
  check_username(username); check_password(password)           # check everything before saving
  id <- next_driver_id()
  add_row(DRIVERS_FILE, DRIVER_COLS,
          c(id, name, condition, if (isTRUE(glasses)) "yes" else "no", format(Sys.Date())))
  add_account(username, password, "driver", id)
  id
}

face_folder <- function(id) file.path(FACES_DIR, id)
has_face    <- function(id) length(list.files(face_folder(id))) > 0
delete_face <- function(id) {
  if (!isTRUE(id %in% drivers_table()$driver_id) || !grepl("^[A-Za-z0-9_-]+$", id))
    stop("Driver not found.")
  unlink(face_folder(id), recursive = TRUE)
}

# The driver, the account and the face photo are deleted; the recorded sessions stay
remove_driver <- function(id) {
  d <- drivers_table(); u <- users_table(); cams <- cameras_table()
  if (!isTRUE(id %in% d$driver_id)) stop("Driver not found.")
  if (id %in% busy_now()$drivers) stop("Stop the running session of ", id, " first.")
  own <- cams$camera_name[cams$driver_id %in% id]
  if (length(own)) stop("First remove the camera of this driver: ", paste(own, collapse = ", "))
  delete_face(id)
  write_settings(u[!(u$driver_id %in% id), ], USERS_FILE, USER_COLS)
  write_settings(d[!(d$driver_id %in% id), ], DRIVERS_FILE, DRIVER_COLS)
}

# --- Cameras ----------------------------------------------------------------
add_camera <- function(name, source, driver_id = "") {
  name <- clean_text(name, "Camera name"); source <- trimws(source)
  cams <- cameras_table()
  if (!grepl("^([0-9]{1,2}|(https?|rtsp|rtmp)://[^[:space:]]+)$", source))
    stop("Source: a webcam number (0, 1, 2 ...) or an address starting with ",
         "http://, https://, rtsp:// or rtmp://")
  if (tolower(name) %in% tolower(cams$camera_name)) stop("There is already a camera with this name.")
  if (source %in% cams$source) stop("This source is already in the list.")
  if (nzchar(driver_id) && !driver_id %in% drivers_table()$driver_id) stop("Driver not found.")
  add_row(CAMERAS_FILE, CAMERA_COLS, c(name, source, if (nzchar(driver_id)) driver_id else NA))
}

remove_camera <- function(name) {
  cams <- cameras_table(); i <- which(cams$camera_name == name)
  if (length(i) == 0) stop("Camera not found.")
  if (any(cams$source[i] %in% busy_now()$cameras)) stop("This camera is in use. Stop its session first.")
  write_settings(cams[-i, ], CAMERAS_FILE, CAMERA_COLS)
}

# --- At the start of the dashboard ------------------------------------------
init_settings <- function() {
  if (!file.exists(CAMERAS_FILE)) add_row(CAMERAS_FILE, CAMERA_COLS, c("Webcam", "0", NA))
  u <- users_table()                                # an older users.csv with readable passwords
  plain <- which(!is_hashed(u$password) & !is.na(u$password))
  if (length(plain)) {
    u$password[plain] <- vapply(u$password[plain], hash_password, "")
    write_settings(u, USERS_FILE, USER_COLS)
    message(length(plain), " password(s) in users.csv are now stored as hashes.")
  }
}
