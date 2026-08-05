FROM maven:3.9.16-amazoncorretto-25 AS build

WORKDIR /workspace

COPY pom.xml ./

RUN mvn dependency:go-offline

COPY src src

RUN mvn clean package -DskipTests

FROM amazoncorretto:25

WORKDIR /app

COPY --from=build /workspace/target/*.jar app.jar

EXPOSE 8080

ENTRYPOINT ["java", "-jar", "app.jar"]
