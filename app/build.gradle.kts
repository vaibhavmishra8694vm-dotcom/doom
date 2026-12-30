plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val doomVersionName: String = (project.findProperty("versionName") as String?)
    ?.takeIf { it.isNotBlank() } ?: "1.0.0"
val doomVersionCode: Int = (project.findProperty("versionCode") as String?)
    ?.toIntOrNull()?.coerceAtLeast(1) ?: 1

val keystorePath: String? = System.getenv("KEYSTORE_PATH")?.takeIf { it.isNotBlank() }
val storePasswordEnv: String? = System.getenv("STORE_PASSWORD")?.takeIf { it.isNotBlank() }
val keyAliasEnv: String? = System.getenv("KEY_ALIAS")?.takeIf { it.isNotBlank() }
val keyPasswordEnv: String? = System.getenv("KEY_PASSWORD")?.takeIf { it.isNotBlank() }
val hasReleaseSigning: Boolean =
    keystorePath != null &&
    file(keystorePath).isFile &&
    storePasswordEnv != null &&
    keyAliasEnv != null &&
    keyPasswordEnv != null

android {
    namespace = "com.example.doom"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.doom"
        minSdk = 26
        targetSdk = 35
        versionCode = doomVersionCode
        versionName = doomVersionName

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = file(keystorePath!!)
                storePassword = storePasswordEnv
                keyAlias = keyAliasEnv
                keyPassword = keyPasswordEnv
            }
        }
    }

    buildTypes {
        getByName("debug") {
            isMinifyEnabled = false
        }
        getByName("release") {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            if (hasReleaseSigning) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        buildConfig = true
    }

    sourceSets {
        getByName("main") {
            jniLibs.srcDirs("src/main/jniLibs")
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
}
