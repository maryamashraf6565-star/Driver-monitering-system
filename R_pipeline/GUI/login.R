# ============================================================================
# login.R  —  Login, and the first start (create the admin account)
# ============================================================================

# After 5 wrong passwords the account waits a minute (against guessing)
MAX_FAILED <- 5; WAIT_S <- 60
FAILED <- new.env()

# Returns list(ok = TRUE/FALSE, user = row or NULL, error = text or NULL)
authenticate_user <- function(username, password) {
  wrong <- list(ok = FALSE, user = NULL, error = "Invalid username or password.")
  if (is.null(username) || is.null(password) || !nzchar(trimws(username)) || !nzchar(password))
    return(wrong)
  name <- tolower(trimws(username))
  u    <- users_table()
  hit  <- u[tolower(u$username) %in% name, , drop = FALSE]
  if (nrow(hit) == 0) return(wrong)

  f <- FAILED[[name]]
  if (!is.null(f) && f$n >= MAX_FAILED) {
    if (difftime(Sys.time(), f$time, units = "secs") < WAIT_S)
      return(list(ok = FALSE, user = NULL,
                  error = "Too many wrong passwords. Wait a minute and try again."))
    f <- NULL
  }
  if (!password_ok(password, hit$password[1])) {
    FAILED[[name]] <- list(n = if (is.null(f)) 1 else f$n + 1, time = Sys.time())
    return(wrong)
  }
  FAILED[[name]] <- NULL
  list(ok = TRUE, user = as.list(hit[1, c("username", "role", "driver_id")]), error = NULL)
}

# The first admin can only be created on the computer that runs the dashboard
is_local <- function(session) isTRUE(session$request$REMOTE_ADDR %in% c("127.0.0.1", "::1"))

# A page in the middle of the screen, without the sidebar
start_page <- function(title, error, ...) {
  tagList(
    tags$style(HTML("
      .main-sidebar, .sidebar-toggle { display: none !important; }
      .content-wrapper { margin-left: 0 !important; }
      .login-wrap { max-width: 420px; margin: 70px auto 0 auto; }
    ")),
    div(class = "login-wrap", box(width = 12, title = title,
      if (!is.null(error) && nzchar(error))
        div(style = "color:#ef4444; font-weight:600; margin-bottom:10px;", error),
      ...))
  )
}

login_ui <- function(error = NULL) {
  start_page("LOGIN", error,
    textInput("username", "USERNAME", placeholder = "username"),
    passwordInput("password", "PASSWORD", placeholder = "••••••••"),
    actionButton("do_login", "SIGN IN", icon = icon("sign-in-alt"),
                 class = "btn-primary", width = "100%"),
    helpText("Drivers see their own sessions, the admin sees all of them.")
  )
}

setup_ui <- function(error = NULL, local = TRUE) {
  if (!local) return(start_page("NOT SET UP YET", NULL,
    helpText("Open the dashboard on the computer it runs on to create the admin account.")))
  start_page("WELCOME · CREATE THE ADMIN ACCOUNT", error,
    helpText("The admin adds drivers and cameras, and sees all sessions."),
    textInput("setup_username", "USERNAME", value = "admin"),
    passwordInput("setup_password", "PASSWORD (8 OR MORE CHARACTERS)"),
    passwordInput("setup_repeat", "REPEAT THE PASSWORD"),
    actionButton("do_setup", "CREATE ACCOUNT", icon = icon("user-shield"),
                 class = "btn-primary", width = "100%")
  )
}
