plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    dependencies { testImplementation("junit:junit:4.13.2") }
}

android {
    namespace = "ru.cosmosa27.backgammon"
    compileSdk = 35

    defaultConfig {
        applicationId = "ru.cosmosa27.backgammon"
        minSdk = 23
        targetSdk = 35
        versionCode = 2
        versionName = "1.1"
    }

    testOptions { unitTests.isReturnDefaultValues = true }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions { unitTests.isReturnDefaultValues = true }

    kotlinOptions {
        jvmTarget = "17"
    }
}
