package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.error;

import jakarta.persistence.EntityNotFoundException;
import org.jspecify.annotations.NonNull;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

@RestControllerAdvice
public class ApiExceptionHandler {

	@ExceptionHandler(EntityNotFoundException.class)
	public ResponseEntity<@NonNull ApiErrorResponse> handleEntityNotFound(EntityNotFoundException exception) {
		return ResponseEntity.badRequest().body(new ApiErrorResponse(exception.getMessage()));
	}
}
