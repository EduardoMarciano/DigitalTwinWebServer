package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.health;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation.ApplicationInformation;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation.ApplicationInformationService;

import java.time.Clock;
import java.time.OffsetDateTime;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import static org.springframework.http.HttpStatus.SERVICE_UNAVAILABLE;

@RestController
@RequestMapping("/api/health")
public class HealthController {

	@Autowired
	private Clock clock;

    @Autowired
    private ApplicationInformationService ApplicationInformationService;

    @GetMapping
    public ResponseEntity<@NonNull HealthResponse> health() {
        ApplicationInformation appInformation = this.ApplicationInformationService.getApplicationInformation();
        if (appInformation != null) {
            return ResponseEntity.ok(
                    new HealthResponse("UP", OffsetDateTime.now(this.clock), appInformation.getApplicationName()));
        }
        return ResponseEntity.status(SERVICE_UNAVAILABLE)
                .body(new HealthResponse("DOWN", OffsetDateTime.now(this.clock), ""));
    }
}
