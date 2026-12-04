plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}
android {
    namespace = "ru.cosmosa27.backgammon"
    compileSdk = 35
    defaultConfig {
        applicationId = "ru.cosmosa27.backgammon"
        minSdk = 23
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }
}
