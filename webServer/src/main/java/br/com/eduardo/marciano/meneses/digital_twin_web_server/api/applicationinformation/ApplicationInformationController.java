package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata.ApplicationInformation;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.metadata.ApplicationInformationService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/application-information")
public class ApplicationInformationController {

	@Autowired
	private ApplicationInformationService applicationInformationService;

	@GetMapping
	public ApplicationInformationResponse applicationInformation() {
		ApplicationInformation information = this.applicationInformationService.getApplicationInformation();
		return new ApplicationInformationResponse(
				information.getId(),
				information.getApplicationName()
		);
	}
}
