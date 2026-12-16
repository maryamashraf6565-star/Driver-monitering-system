# ============================================================================
# admin.R  —  MANAGE tab (admin: drivers, cameras, admins) and ACCOUNT tab (everybody)
#             The rules and the files are in settings.R
# ============================================================================
below_label <- function(...) div(style = "margin-top:25px;", ...)     # button next to a text field

manage_ui <- function() {
  tagList(
    fluidRow(
      box(width = 6, title = "ADD DRIVER",
        textInput("new_name", "NAME"),
        fluidRow(
          column(6, selectInput("new_condition", "HEALTH PROFILE", choices = CONDITIONS)),
          column(6, below_label(checkboxInput("new_glasses", "Wears glasses")))),
        fluidRow(
          column(6, textInput("new_username", "USERNAME")),
          column(6, passwordInput("new_password", "FIRST PASSWORD"))),
        actionButton("add_driver", "ADD DRIVER", icon = icon("user-plus"), class = "btn-primary"),
        helpText("Drivers with a health condition are escalated faster when they do not react.",
                 "The driver can change the password after the first login.")),
      box(width = 6, title = "ADD CAMERA",
        textInput("camera_name", "NAME", placeholder = "Car 12"),
        textInput("camera_source", "SOURCE", placeholder = "0   or   http://192.168.1.20:8080/video"),
        selectInput("camera_driver", "WHO MAY USE IT", choices = c("All drivers" = "")),
        actionButton("add_camera", "ADD CAMERA", icon = icon("video"), class = "btn-primary"),
        helpText("Webcam, or a phone app that acts as a webcam: its number (0, 1, 2 ...).",
                 "Network camera: its video address (http, https, rtsp or rtmp)."))
    ),
    fluidRow(
      box(width = 7, title = "DRIVERS",
        DTOutput("drivers_list"), hr(),
        selectInput("driver_pick", "DRIVER", choices = NULL),
        fluidRow(
          column(6, passwordInput("driver_password", "NEW PASSWORD")),
          column(6, below_label(actionButton("driver_reset", "SET PASSWORD", icon = icon("key"))))),
        actionButton("driver_face", "FORGET FACE", icon = icon("user-slash")),
        actionButton("driver_remove", "REMOVE DRIVER", icon = icon("trash")),
        helpText("FORGET FACE: the face is learned again in the driver's next session.")),
      box(width = 5, title = "CAMERAS",
        DTOutput("cameras_list"), hr(),
        selectInput("camera_pick", "CAMERA", choices = NULL),
        actionButton("camera_remove", "REMOVE CAMERA", icon = icon("trash")))
    ),
    fluidRow(
      box(width = 12, title = "ADMINS",
        fluidRow(
          column(4, textInput("admin_username", "USERNAME")),
          column(4, passwordInput("admin_password", "PASSWORD")),
          column(4, below_label(actionButton("add_admin", "ADD ADMIN", icon = icon("user-shield"),
                                             class = "btn-primary")))),
        fluidRow(
          column(4, selectInput("admin_pick", "ADMIN", choices = NULL)),
          column(4, below_label(actionButton("admin_remove", "REMOVE ADMIN", icon = icon("trash"))))))
    )
  )
}

account_ui <- function() {
  fluidRow(box(width = 6, title = "CHANGE MY PASSWORD",
    passwordInput("my_old", "CURRENT PASSWORD"),
    passwordInput("my_new", "NEW PASSWORD (8 OR MORE CHARACTERS)"),
    passwordInput("my_repeat", "REPEAT THE NEW PASSWORD"),
    actionButton("my_change", "CHANGE PASSWORD", icon = icon("key"), class = "btn-primary")))
}

# Called once in server(). `me` = reactiveVal with the logged-in user
admin_server <- function(input, output, session, me) {
  # read from the file every time: the rights may have been taken away a second ago
  require_admin <- function() {
    u <- users_table()
    req(!is.null(me()), any(u$username == me()$username & u$role %in% "admin"))
  }
  # runs an action and shows its result or its error message
  run <- function(expr, done, clear = NULL) tryCatch({
    force(expr)
    for (id in clear) updateTextInput(session, id, value = "")
    showNotification(done, type = "message", duration = 5)
  }, error = function(e) showNotification(conditionMessage(e), type = "error", duration = 8))

  # ---- lists ----
  observe({
    SETTINGS_CHANGED(); req(is_admin(me()), identical(input$sidebarMenu, "manage"))
    drivers <- driver_choices(); users <- users_table()
    updateSelectInput(session, "driver_pick", choices = drivers, selected = isolate(input$driver_pick))
    updateSelectInput(session, "camera_driver", choices = c("All drivers" = "", drivers))
    updateSelectInput(session, "camera_pick", choices = cameras_table()$camera_name)
    updateSelectInput(session, "admin_pick", choices = users$username[users$role %in% "admin"])
  })
  list_of <- function(d, empty) datatable(d, rownames = FALSE, selection = "none",
    options = list(dom = "tp", pageLength = 10, scrollX = TRUE, language = list(emptyTable = empty)))

  output$drivers_list <- renderDT({
    SETTINGS_CHANGED(); req(is_admin(me()), identical(input$sidebarMenu, "manage"))
    d <- drivers_table(); u <- users_table()
    face <- vapply(d$driver_id, has_face, NA, USE.NAMES = FALSE)
    list_of(data.frame(id = d$driver_id, name = d$nickname,
                       username = u$username[match(d$driver_id, u$driver_id)],
                       health = d$condition, glasses = d$glasses,
                       face = ifelse(face, "saved", "at first session")),
            "No drivers yet. Add the first one above.")
  })
  output$cameras_list <- renderDT({
    SETTINGS_CHANGED(); req(is_admin(me()))
    cams <- cameras_table(); drivers <- driver_choices()
    list_of(data.frame(name = cams$camera_name, source = hide_login(cams$source),
                       driver = ifelse(is.na(cams$driver_id), "all drivers",
                                       names(drivers)[match(cams$driver_id, drivers)])),
            "No cameras yet. Add the first one above.")
  })

  # ---- add ----
  observeEvent(input$add_driver, {
    require_admin()
    run(add_driver(input$new_name, input$new_condition, input$new_glasses,
                   input$new_username, input$new_password),
        "Driver added.", c("new_name", "new_username", "new_password"))
  })
  observeEvent(input$add_camera, {
    require_admin()
    run(add_camera(input$camera_name, input$camera_source, input$camera_driver),
        "Camera added.", c("camera_name", "camera_source"))
  })
  observeEvent(input$add_admin, {
    require_admin()
    run(add_account(input$admin_username, input$admin_password, "admin"),
        "Admin added.", c("admin_username", "admin_password"))
  })
  observeEvent(input$driver_reset, {
    require_admin()
    u <- users_table()
    run(set_password(u$username[u$driver_id %in% input$driver_pick], input$driver_password),
        "Password changed.", "driver_password")
  })

  # ---- remove: ask first ----
  pending <- NULL
  ask <- function(question, action, done) {
    pending <<- list(action = action, done = done)
    showModal(modalDialog(question, title = "Are you sure?", easyClose = TRUE, footer = tagList(
      modalButton("CANCEL"), actionButton("confirm", "YES", class = "btn-primary"))))
  }
  observeEvent(input$confirm, {
    require_admin()
    p <- pending; pending <<- NULL; removeModal()
    if (!is.null(p)) run(p$action(), p$done)
  })
  observeEvent(input$driver_remove, {
    require_admin(); id <- req(input$driver_pick)
    ask(paste0("Remove ", id, "? The account and the face photo are deleted, the recorded sessions stay."),
        function() remove_driver(id), "Driver removed.")
  })
  observeEvent(input$driver_face, {
    require_admin(); id <- req(input$driver_pick)
    ask(paste0("Delete the saved face of ", id, "?"),
        function() { delete_face(id); SETTINGS_CHANGED(SETTINGS_CHANGED() + 1) }, "Face deleted.")
  })
  observeEvent(input$camera_remove, {
    require_admin(); name <- req(input$camera_pick)
    ask(paste0("Remove the camera '", name, "'?"), function() remove_camera(name), "Camera removed.")
  })
  observeEvent(input$admin_remove, {
    require_admin(); name <- req(input$admin_pick)
    ask(paste0("Remove the admin '", name, "'?"), function() remove_admin(name), "Admin removed.")
  })

  # ---- own password ----
  observeEvent(input$my_change, {
    user <- req(me())
    run({
      if (!authenticate_user(user$username, input$my_old)$ok) stop("The current password is wrong.")
      if (!identical(input$my_new, input$my_repeat)) stop("The two new passwords are different.")
      set_password(user$username, input$my_new)
    }, "Password changed.", c("my_old", "my_new", "my_repeat"))
  })
}
